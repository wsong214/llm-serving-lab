"""Summarize fresh sweeps without mixing GPU sessions or offered rates."""

import csv
import json
from collections import defaultdict
from statistics import median

from workload import BURST_WORKLOADS
from trace_analysis import CASES, COLORS, LABELS, Trace, drain_time, json_lines, plt, save_figure, write_rows


def load_sweep(runs, workloads, cases):
    rows = []
    environments = set()
    for run in runs:
        metadata = json.loads((run / "run.json").read_text())
        args = metadata["args"]
        environments.add((
            metadata["gpu"]["uuid"], metadata["driver"], metadata["vllm"], metadata["model_revision"],
            args["requests"], args["repeats"], args["seed"], args["gpu_utilization"],
        ))
        with (run / "results.csv").open(newline="") as handle:
            records = list(csv.DictReader(handle))
        expected = {(case, workload, str(repeat)) for case in cases for workload in workloads
                    for repeat in range(1, args["repeats"] + 1)}
        observed = {(row["case"], row["workload"], row["repeat"]) for row in records}
        if expected != observed or len(expected) != len(records):
            raise ValueError(f"{run.name}: sweep rows do not match the planned matrix")

        for row in records:
            case, workload, repeat = (row[key] for key in ("case", "workload", "repeat"))
            total = args["requests"]
            expected_chunked = case != "baseline"
            expected_long = total // 10 if workload in ("mixed", *BURST_WORKLOADS) else 0
            if (row["status"] != "measured" or row["chunked_effective"] != str(expected_chunked)
                    or row["errors"] != "0" or int(row["requests"]) != total
                    or int(row["long_requests"]) != expected_long
                    or float(row["request_rate"]) != args["rate"]):
                raise ValueError(f"{run.name}: incomplete or inconsistent repeat for {case} / {workload}")
            raw = json_lines((run / f"{case}.{workload}.{repeat}.jsonl").read_text())
            if len(raw) != total:
                raise ValueError(f"{run.name}: trace count does not match results")
            row["drain_after_last_arrival_s"] = drain_time([Trace(**record) for record in raw])
            row["run"] = run.name
            rows.append(row)
    if len(environments) != 1:
        raise ValueError("Sweep comparisons require a single GPU session and matching run settings")
    return rows


def plot_load_sweep(rows, destination):
    by_group = defaultdict(list)
    for row in rows:
        by_group[row["case"], row["workload"], float(row["request_rate"])].append(row)
    rates = sorted({float(row["request_rate"]) for row in rows})
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    metrics = (
        ("short_ttft_p99_ms", "Short p99 TTFT (ms)"),
        ("short_e2e_p99_ms", "Short p99 end to end (ms)"),
        ("output_tok_s", "Output tokens / second"),
        ("drain_after_last_arrival_s", "Drain after last arrival (s)"),
    )
    for ax, (metric, ylabel) in zip(axes.flat, metrics, strict=True):
        for case, label, color in zip(CASES, LABELS, COLORS, strict=True):
            for workload, style, marker, suffix in (
                ("short_only", "--", "o", "short only"), ("mixed", "-", "D", "mixed"),
            ):
                values = [[float(row[metric]) for row in by_group[case, workload, rate]] for rate in rates]
                centers = [median(group) for group in values]
                low = [center - min(group) for center, group in zip(centers, values)]
                high = [max(group) - center for center, group in zip(centers, values)]
                ax.errorbar(rates, centers, yerr=[low, high], fmt=marker + style, capsize=2,
                            color=color, label=f"{label} / {suffix}")
        ax.set(xticks=rates, ylabel=ylabel, xlabel="Offered requests / second")
        ax.grid(alpha=.2)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("Offered load · median and range across repeats")
    save_figure(fig, destination / "load_sweep.png")


def plot_budget_sweep(rows, destination):
    by_case = defaultdict(list)
    for row in rows:
        by_case[row["case"]].append(row)
    cases = sorted(by_case, key=lambda case: (case != "baseline", int(by_case[case][0]["max_batched_tokens"])))
    labels = [("Off" if case == "baseline" else "On") + f" · {by_case[case][0]['max_batched_tokens']}"
              for case in cases]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    metrics = (
        (("short_ttft_p99_ms", "short_e2e_p99_ms"), "Short p99 latency (ms)"),
        (("long_ttft_p95_ms",), "Long p95 TTFT (ms)"),
        (("output_tok_s",), "Output tokens / second"),
        (("gpu_peak_mib",), "Sampled peak GPU memory (MiB)"),
    )
    for ax, (keys, ylabel) in zip(axes.flat, metrics, strict=True):
        for x, case in enumerate(cases):
            for i, metric in enumerate(keys):
                values = [float(row[metric]) for row in by_case[case]]
                offset = (-.14, .14)[i] if len(keys) == 2 else 0
                color = (COLORS[0], COLORS[2])[i]
                label = ("TTFT", "End to end")[i] if len(keys) == 2 and x == 0 else None
                ax.scatter([x + offset] * len(values), values, color=color, alpha=.4)
                ax.scatter(x + offset, median(values), marker="D", color=color, s=44, zorder=3,
                           label=label)
        ax.set(xticks=range(len(cases)), xticklabels=labels, ylabel=ylabel)
        ax.grid(axis="y", alpha=.2)
    axes[0, 0].legend(frameon=False)
    fig.suptitle(f"Prefill token budget · mixed load at {float(rows[0]['request_rate']):g} requests/s")
    save_figure(fig, destination / "budget_sweep.png")


def summarize_load(runs, destination):
    rows = load_sweep(runs, ("short_only", "mixed"), CASES)
    write_rows(destination / "load_sweep_results.csv", rows)
    plot_load_sweep(rows, destination)


def summarize_budgets(run, budgets, destination):
    rows = load_sweep([run], ("mixed",), ("baseline", *(f"chunked_{budget}" for budget in budgets)))
    write_rows(destination / "budget_sweep_results.csv", rows)
    plot_budget_sweep(rows, destination)


def summarize_bursts(run, destination, *, chunked_budget=1024):
    """Check pairing and compare burst minus spread within each setting and seed."""
    rows = load_sweep([run], BURST_WORKLOADS, ("baseline", f"chunked_{chunked_budget}"))
    pairs = defaultdict(dict)
    schedules = {}
    for row in rows:
        stem = ".".join(row[field] for field in ("case", "workload", "repeat"))
        traces = [Trace(**d) for d in json_lines((run / f"{stem}.jsonl").read_text())]
        start = traces[0].scheduled_s
        offsets = [round(t.scheduled_s - start, 6) for t in traces]
        expected = schedules.setdefault(row["repeat"], offsets)
        if any(abs(a - b) > 2e-6 for a, b in zip(offsets, expected, strict=True)):
            raise ValueError(f"{stem}: scheduled arrivals differ across the matched runs")

        # This counts client-observed requests awaiting their first token.
        events = [(t.sent_s, 1) for t in traces] + [(t.token_events[0][0], -1) for t in traces]
        waiting = peak = 0
        for _, delta in sorted(events, key=lambda event: (event[0], -event[1])):
            waiting += delta
            peak = max(peak, waiting)
        row["peak_awaiting_first_token"] = peak
        pairs[row["case"], row["repeat"], row["seed"]][row["workload"]] = row

    metrics = ("short_ttft_p99_ms", "short_e2e_p99_ms", "long_ttft_p95_ms", "output_tok_s",
               "drain_after_last_arrival_s", "peak_awaiting_first_token")
    changes = []
    for (case, repeat, seed), pair in pairs.items():
        spread, burst = (pair[name] for name in BURST_WORKLOADS)
        changes.append({
            "case": case, "repeat": repeat, "seed": seed,
            **{f"{metric}_burst_minus_spread": float(burst[metric]) - float(spread[metric])
               for metric in metrics},
        })
    destination.mkdir(parents=True, exist_ok=True)
    write_rows(destination / "burst_results.csv", rows)
    write_rows(destination / "burst_paired_changes.csv", changes)
    return changes
