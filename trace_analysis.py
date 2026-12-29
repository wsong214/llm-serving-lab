"""Audit exported traces and plot measured behavior on a CPU."""

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import median
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from benchmark import bulk_metrics, quantile, summarize_probe
from workload import LONG, OUTPUT, PROBE_GAPS, PROBE_OUTPUT, SHORT, Trace, probe_metrics


CASES = ("baseline", "chunked_8192", "chunked_1024")
LABELS = ("Off · 8192", "On · 8192", "On · 1024")
COLORS = ("#376485", "#868092", "#b34d38")


def json_lines(data):
    return [json.loads(line) for line in data.splitlines() if line]


def write_rows(path, rows):
    with path.open("w", newline="") as handle:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def check_metrics(row, measured, label):
    for key, value in measured.items():
        actual = row.get(key)
        if isinstance(value, (float, int)):
            agrees = actual not in (None, "") and math.isclose(float(actual), value, rel_tol=1e-10,
                                                                abs_tol=1e-7)
        else:
            agrees = actual == value or (value is None and actual == "")
        if not agrees:
            raise ValueError(f"{label}: {key} is {actual!r} in CSV, recomputed {value!r}")


def check_stream(trace, prompt, output):
    times = [time for time, _ in trace.token_events]
    if (trace.error or trace.prompt_tokens != prompt or trace.output_tokens != output
            or sum(count for _, count in trace.token_events) != output or not times
            or times != sorted(times) or trace.done_s is None
            or not trace.scheduled_s <= trace.sent_s <= times[0] <= trace.done_s
            or times[-1] > trace.done_s):
        raise ValueError(f"Invalid stream for request {trace.request_id}")


def first_token_ms(trace):
    return (trace.token_events[0][0] - trace.sent_s) * 1000


def drain_time(traces):
    return max(t.done_s for t in traces) - max(t.scheduled_s for t in traces)


def audit_split(read, split):
    rows = list(csv.DictReader(read("results.csv").decode().splitlines()))
    meta = json.loads(read("run.json"))
    if not rows:
        raise ValueError(f"{split} results.csv is empty")
    settings = {}
    bulk, pairs, examples = {}, [], {}
    for row in rows:
        case, workload, repeat = (row[key] for key in ("case", "workload", "repeat"))
        stem = f"{case}.{workload}.{repeat}"
        if case not in settings:
            config = json.loads(read(f"{case}.config.json"))
            settings[case] = config["scheduler_config"]
            if config["cache_config"]["enable_prefix_caching"]:
                raise ValueError(f"{split}/{case} used prefix caching")
        scheduler = settings[case]
        if (row["chunked_effective"] != str(scheduler["enable_chunked_prefill"])
                or int(row["max_batched_tokens"]) != scheduler["max_num_batched_tokens"]
                or int(row["max_seqs"]) != scheduler["max_num_seqs"]):
            raise ValueError(f"{split}/{stem}: scheduler settings do not match the server config")
        if row["status"] not in ("measured", "no overlap"):
            raise ValueError(f"{split}/{stem} is {row['status']}")
        records = json_lines(read(stem + ".jsonl"))
        if workload == "probe":
            if len(records) != meta["args"]["probe_trials"]:
                raise ValueError(f"{stem}: wrong number of probe pairs")
            for record in records:
                control, treatment, long = [
                    Trace(**record[name]) for name in ("control", "treatment", "neighbor")
                ]
                for trace, prompt, output in (
                    (control, SHORT, PROBE_OUTPUT), (treatment, SHORT, PROBE_OUTPUT), (long, LONG, OUTPUT),
                ):
                    check_stream(trace, prompt, output)
                metrics = probe_metrics(control, treatment, long)
                check_metrics(record, metrics, stem)
                pairs.append({"split": split, "case": case, "repeat": int(repeat),
                              "trial": record["trial"], "treatment_first": record["treatment_first"],
                              **metrics})
                if metrics["status"] == "measured":
                    pairs[-1]["paired_delta_ms"] = (
                        metrics["treatment_max_gap_ms"] - metrics["control_max_gap_ms"]
                    )
                    examples[case, int(repeat), record["trial"]] = (control, treatment, long)
            check_metrics(row, summarize_probe(records), stem)
            continue

        traces = [Trace(**record) for record in records]
        for trace in traces:
            check_stream(trace, LONG if trace.kind == "long" else SHORT, OUTPUT)
        count = meta["args"]["requests"]
        expected_long = count // 10 if workload == "mixed" else 0
        if [t.request_id for t in traces] != list(range(count)) or sum(
            t.kind == "long" for t in traces
        ) != expected_long:
            raise ValueError(f"{split}/{stem} has unexpected IDs or workload mix")
        samples = json_lines(read(stem + ".memory.jsonl"))
        start = traces[0].scheduled_s
        check_metrics(row, bulk_metrics(start, traces, samples, count), stem)
        row["drain_after_last_arrival_s"] = drain_time(traces)
        bulk[case, workload, int(repeat)] = traces

    schedules = {}
    long_ids = {}
    for (case, workload, repeat), traces in bulk.items():
        offsets = [t.scheduled_s - traces[0].scheduled_s for t in traces]
        reference = schedules.setdefault(repeat, offsets)
        if len(reference) != len(offsets) or any(
            not math.isclose(a, b, abs_tol=1e-8) for a, b in zip(reference, offsets)
        ):
            raise ValueError(f"{split}: mismatched arrival schedules")
        if workload == "mixed":
            ids = {t.request_id for t in traces if t.kind == "long"}
            if ids != long_ids.setdefault(repeat, ids):
                raise ValueError(f"{split}: mismatched slots for long prompts")

    matched = []
    for (case, workload, repeat), mixed in bulk.items():
        if workload != "mixed":
            continue
        short = bulk[case, "short_only", repeat]
        ids = [t.request_id for t in mixed if t.kind == "short"]
        control, treatment = [short[i] for i in ids], [mixed[i] for i in ids]
        matched.append({
            "split": split, "case": case, "repeat": repeat, "matched_short_requests": len(ids),
            "short_only_ttft_p99_ms": quantile([first_token_ms(t) for t in control], .99),
            "mixed_ttft_p99_ms": quantile([first_token_ms(t) for t in treatment], .99),
            "median_paired_ttft_change_ms": median(
                first_token_ms(b) - first_token_ms(a) for a, b in zip(control, treatment, strict=True)
            ),
        })
    return meta, rows, bulk, pairs, examples, matched


def save_figure(fig, path):
    fig.savefig(path, dpi=150)
    plt.close(fig)


def decode_timeline(pairs, examples, destination):
    baseline = [row for row in pairs if row["case"] == "baseline" and "paired_delta_ms" in row]
    center = median(row["paired_delta_ms"] for row in baseline)
    eligible = [row for row in baseline if all(
        (case, row["repeat"], row["trial"]) in examples for case in CASES
    )]
    chosen = min(eligible, key=lambda row: abs(row["paired_delta_ms"] - center))
    repeat, trial = chosen["repeat"], chosen["trial"]

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), sharex=True, sharey=True, layout="constrained")
    for ax, case, label in zip(axes, CASES, LABELS, strict=True):
        control, treatment, long = examples[case, repeat, trial]
        origin = treatment.token_events[0][0]
        ax.axvspan(
            (long.sent_s - origin) * 1000, (long.token_events[0][0] - origin) * 1000,
            color="#dfa251", alpha=.27, label="Long request TTFT window",
        )
        for trace, name, color in [(control, "Short alone", COLORS[0]), (treatment, "With long arrival", COLORS[2])]:
            events = trace.token_events[:PROBE_GAPS + 1]
            start = events[0][0]
            elapsed = [(time - start) * 1000 for time, _ in events]
            cumulative = []
            for _, count in events:
                cumulative.append((cumulative[-1] if cumulative else 0) + count)
            ax.step(elapsed, cumulative, where="post", label=name, color=color, linewidth=2)
        ax.set_title(label)
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Streamed short tokens")
    axes[0].legend(fontsize=8, loc="lower right")
    fig.supxlabel("Milliseconds since the short request's first token")
    fig.suptitle(f"Short-request decode progress · repeat {repeat}, trial {trial}")
    save_figure(fig, destination / "decode_timeline.png")
    return repeat, trial


def decode_distribution(pairs, destination):
    data = [[r for r in pairs if r["case"] == case and r["status"] == "measured"] for case in CASES]
    fig, ax = plt.subplots(figsize=(8, 4.4), layout="constrained")
    for x, group in enumerate(data):
        for repeat, color in enumerate(COLORS, start=1):
            subset = [r for r in group if r["repeat"] == repeat]
            x_offsets = [x + (repeat - 2) * .18 + (i - (len(subset) - 1) / 2) * .009
                         for i in range(len(subset))]
            ax.scatter(x_offsets, [r["paired_delta_ms"] for r in subset], color=color, alpha=.75,
                       label=f"Repeat {repeat}" if x == 0 else None)
        center = median(r["paired_delta_ms"] for r in group)
        ax.hlines(center, x - .3, x + .3, color="#20262b", linewidth=2)
    ax.axhline(0, color="#77818b", linestyle="--", linewidth=1)
    ax.set_xticks(range(len(LABELS)), [f"{label}\n{len(group)} pairs" for label, group in zip(LABELS, data)])
    ax.set_ylabel("With-long minus alone max gap (ms)")
    ax.set_title("Change in each short request’s largest early decode gap")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=.2)
    save_figure(fig, destination / "decode_gap_distribution.png")


def plot_queue(bulk, destination):
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(9, 6), layout="constrained")
    for workload, label, color in [("short_only", "Short only", COLORS[0]), ("mixed", "Mixed", COLORS[2])]:
        traces = bulk["baseline", workload, 1]
        start = traces[0].scheduled_s
        changes = sorted([(t.sent_s - start, 1) for t in traces]
                         + [(t.token_events[0][0] - start, -1) for t in traces])
        waiting, counts = 0, []
        for _, delta in changes:
            waiting += delta
            counts.append(waiting)
        axes[0].step([t for t, _ in changes], counts, where="post", color=color, label=label)
        short = [trace for trace in traces if trace.kind == "short"]
        axes[1].scatter([t.sent_s - start for t in short], [first_token_ms(t) for t in short],
                        color=color, label=label, alpha=.5, s=12)
    axes[0].set_ylabel("Sent, awaiting first token")
    axes[1].set_ylabel("Short-request TTFT (ms)")
    axes[1].set_xlabel("Seconds since replay started")
    axes[0].legend(frameon=False)
    for ax in axes:
        ax.grid(alpha=.2)
    fig.suptitle("Baseline backlog from the client's perspective · repeat 1")
    save_figure(fig, destination / "arrival_backlog.png")


def analyze_archive(archive, destination):
    destination.mkdir(parents=True, exist_ok=True)
    audited = {}
    with ZipFile(archive) as bundle:
        for split in ("smoke", "full"):
            audited[split] = audit_split(lambda name: bundle.read(f"{split}/{name}"), split)
    meta, rows, bulk, pairs, examples, matched = audited["full"]
    write_rows(destination / "audited_full_results.csv", rows)
    write_rows(destination / "matched_short_requests.csv", matched)
    write_rows(destination / "decode_probe_pairs.csv", pairs)
    repeat, trial = decode_timeline(pairs, examples, destination)
    decode_distribution(pairs, destination)
    plot_queue(bulk, destination)
    return {
        "gpu": meta["gpu"]["name"], "vllm": meta["vllm"], "model": meta["model"],
        "rate": meta["args"]["rate"], "smoke_rows": len(audited["smoke"][1]),
        "full_rows": len(rows), "replayed_requests": sum(int(row["requests"]) for row in rows if row["requests"]),
        "probe_pairs": len(pairs), "overlapping_pairs": len(examples),
        "timeline_repeat": repeat, "timeline_trial": trial,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(analyze_archive(args.archive, args.out), indent=2))


if __name__ == "__main__":
    main()
