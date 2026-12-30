"""Compute latency-target attainment from completed bulk replays."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path
from statistics import median
from zipfile import ZipFile

from trace_analysis import Trace, check_stream, first_token_ms, json_lines, plt, save_figure, write_rows
from workload import LONG, OUTPUT, SHORT


# Per-class TTFT in milliseconds, followed by mean time per output token.
TARGETS = {
    "tight": {"short": (250, 30), "long": (500, 30)},
    "interactive": {"short": (1000, 40), "long": (2000, 40)},
    "relaxed": {"short": (4000, 60), "long": (8000, 60)},
}


def goodput_rows(traces):
    by_kind = defaultdict(list)
    for trace in traces:
        check_stream(trace, {"short": SHORT, "long": LONG}[trace.kind], OUTPUT)
        tpot = (trace.token_events[-1][0] - trace.token_events[0][0]) * 1000 / (trace.output_tokens - 1)
        by_kind[trace.kind].append((first_token_ms(trace), tpot))
    duration = max(t.done_s for t in traces) - min(t.scheduled_s for t in traces)
    for profile, targets in TARGETS.items():
        for kind, timings in sorted(by_kind.items()):
            ttft, tpot = targets[kind]
            passed = sum(a <= ttft and b <= tpot for a, b in timings)
            yield {
                "profile": profile, "request_class": kind, "ttft_target_ms": ttft,
                "tpot_target_ms": tpot, "requests": len(timings), "passing": passed,
                "attainment": passed / len(timings), "duration_s": duration,
                "goodput_req_s": passed / duration,
            }


def analyze_goodput(archive, destination):
    rows = []
    with ZipFile(archive) as source:
        for name in sorted(source.namelist()):
            folder = Path(name).parent
            stage = folder.name.split("-", 1)[0]
            if not name.endswith("/results.csv") or stage not in ("load", "budget", "reference"):
                continue
            for row in csv.DictReader(source.read(name).decode().splitlines()):
                if row["workload"] == "probe":
                    continue
                if row["status"] != "measured" or row["errors"] != "0":
                    raise ValueError(f"{folder}: expected a completed bulk replay")
                stem = ".".join(row[field] for field in ("case", "workload", "repeat"))
                traces = [Trace(**record) for record in json_lines(source.read(str(folder / f"{stem}.jsonl")))]
                if len(traces) != int(row["requests"]):
                    raise ValueError(f"{stem}: trace count differs from results.csv")
                rows.extend({
                    "stage": stage, "run": folder.name, **{k: row[k] for k in (
                        "case", "workload", "request_rate", "repeat", "seed", "output_tok_s",
                    )}, **result,
                } for result in goodput_rows(traces))
    if not rows:
        raise ValueError("No follow-up sweep traces found")
    destination.mkdir(parents=True, exist_ok=True)
    write_rows(destination / "goodput.csv", rows)
    plot_goodput(rows, destination)
    return rows


def plot_goodput(rows, destination):
    groups = defaultdict(list)
    for row in rows:
        if row["stage"] == "load" and row["workload"] == "mixed":
            key = (row["request_class"], row["profile"], row["case"], float(row["request_rate"]))
            groups[key].append(row["goodput_req_s"])
    fig, axes = plt.subplots(2, len(TARGETS), figsize=(12, 6), sharex=True, sharey="row",
                             layout="constrained")
    for kind, panels in zip(("short", "long"), axes, strict=True):
        for profile, ax in zip(TARGETS, panels, strict=True):
            for case, label in (("baseline", "Off / 8192"), ("chunked_8192", "On / 8192"),
                                ("chunked_1024", "On / 1024")):
                points = sorted((k[-1], median(v)) for k, v in groups.items() if k[:3] == (kind, profile, case))
                if points:
                    x, y = zip(*points)
                    ax.plot(x, y, marker="o", label=label)
            ax.set_title(f"{kind.capitalize()} · {profile}")
            ax.grid(alpha=.25)
        panels[0].set_ylabel("Passing requests / sec")
    if groups:
        axes[0, 0].legend(frameon=False, fontsize=8)
    fig.supxlabel("Offered requests / sec")
    fig.suptitle("Mixed-load goodput by latency target · median across repeats")
    save_figure(fig, destination / "goodput.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(f"Wrote {len(analyze_goodput(args.archive, args.out))} goodput rows")
