"""Plot completed repeats and calculate paired changes from results.csv."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


LABELS = {
    "baseline": "Baseline · 8192 / 32",
    "chunked_8192": "Chunked · 8192 / 32",
    "chunked_1024": "Chunked · 1024 / 32",
    "limited_seqs": "Seq cap · 8192 / 8",
}
BLUE = "#285c84"
ORANGE = "#b54c2e"


def number(row, metric):
    return float(row[metric]) if row.get(metric) else None


def series(rows, case, workload, metric):
    return [
        number(row, metric)
        for row in rows
        if row["case"] == case and row["workload"] == workload
        and row["status"] == "measured" and number(row, metric) is not None
    ]


def labels_for(rows):
    cases = list(dict.fromkeys(row["case"] for row in rows))
    labels = []
    for case in cases:
        case_rows = [row for row in rows if row["case"] == case]
        first = case_rows[0]
        label = LABELS.get(case, f"Chunked · {first['max_batched_tokens']} / {first['max_seqs']}")
        if case == "baseline":
            modes = {row["chunked_effective"] for row in case_rows}
            if modes == {"False"}:
                label = label.replace("Baseline", "Off")
            elif modes == {"True"}:
                label = label.replace("Baseline", "On (baseline)")
        statuses = {row["status"] for row in case_rows}
        if "measured" not in statuses and "unavailable" in statuses:
            label += "\nUnavailable"
        elif statuses == {"not yet measured"}:
            label += "\nNot yet measured"
        labels.append(label)
    return cases, labels


def draw(ax, rows, cases, labels, workloads, metrics, ylabel):
    shown = False
    for i, (workload, (metric, name, color)) in enumerate(zip(workloads, metrics, strict=True)):
        offset = (-.16, .16)[i] if len(metrics) == 2 else 0
        for x, case in enumerate(cases):
            values = series(rows, case, workload, metric)
            if not values:
                continue
            ax.scatter([x + offset] * len(values), values, marker="o", color=color, alpha=.36)
            ax.scatter(x + offset, median(values), marker="D", color=color, s=42, zorder=3)
            shown = True
        ax.scatter([], [], marker="D", s=36, label=name, color=color)
    ax.set_xticks(range(len(cases)), labels, fontsize=9)
    ax.set_xlim(-.45, len(cases) - .55)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=.25)
    ax.spines[["top", "right"]].set_visible(False)
    if shown:
        ax.legend(loc="upper left", frameon=False, fontsize=9)
    else:
        ax.text(.5, .55, "No measured values", ha="center", transform=ax.transAxes, color="#616872")
        ax.set_yticks([])


def make_plots(rows, destination):
    cases, labels = labels_for(rows)
    if not cases:
        raise ValueError("results CSV contains no experiment rows")
    destination.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), layout="constrained")
    fig.suptitle("Short-request tail latency", fontsize=16, fontweight="bold")
    for ax, metric, label in zip(
        axes, ("short_ttft_p99_ms", "short_e2e_p99_ms"), ("p99 TTFT (ms)", "p99 end to end (ms)")
    ):
        draw(ax, rows, cases, labels, ("short_only", "mixed"),
             [(metric, "Short only", BLUE), (metric, "90% short / 10% long", ORANGE)], label)
    fig.savefig(destination / "tail_latency.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), layout="constrained")
    fig.suptitle("Decode stalls and mixed-load throughput", fontsize=16, fontweight="bold")
    draw(axes[0], rows, cases, labels, ("probe", "probe"), [
        ("probe_control_gap_p50_ms", "Short alone", BLUE),
        ("probe_treatment_gap_p50_ms", "Long arrives during decode", ORANGE),
    ], "Median of trial max gaps (ms)")
    draw(axes[1], rows, cases, labels, ("mixed",),
         [("output_tok_s", "Mixed workload", BLUE)], "Output tokens / second")
    fig.savefig(destination / "decode_throughput.png", dpi=150)
    plt.close(fig)


def paired_changes(rows):
    by_setting = defaultdict(dict)
    for row in rows:
        if row["status"] == "measured":
            name = (row["case"], row["workload"])
            key = (row["repeat"], row["seed"])
            if key in by_setting[name]:
                raise ValueError(f"duplicate measured repeat for {name}, {key}")
            by_setting[name][key] = row

    def changes(reference, variant, metrics):
        left, right = by_setting[reference], by_setting[variant]
        for metric, label in metrics:
            differences = []
            for pair in sorted(left.keys() & right.keys()):
                a, b = number(left[pair], metric), number(right[pair], metric)
                if a is not None and a > 0 and b is not None:
                    differences.append((b - a) / a * 100)
            if differences:
                yield f"  {label}: {median(differences):+.1f}% ({len(differences)} matched repeats)"

    tail = (("short_ttft_p99_ms", "Short TTFT p99"), ("short_e2e_p99_ms", "Short end-to-end p99"))
    for case in dict.fromkeys(row["case"] for row in rows):
        noise = list(changes((case, "short_only"), (case, "mixed"), tail))
        if noise:
            yield f"{case}, mixed versus short-only"
            yield from noise
        if case == "baseline":
            continue
        tuning = list(changes(
            ("baseline", "mixed"), (case, "mixed"),
            (*tail, ("output_tok_s", "Output throughput"), ("gpu_peak_mib", "Peak GPU memory")),
        ))
        if tuning:
            yield f"{case}, mixed versus baseline mixed"
            yield from tuning
        decode = list(changes(
            ("baseline", "probe"), (case, "probe"),
            (("probe_treatment_gap_p50_ms", "Treatment max decode gap"),),
        ))
        if decode:
            yield f"{case}, paired decode probe versus baseline probe"
            yield from decode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--out", type=Path, help="image directory, defaults to the CSV directory")
    args = parser.parse_args()
    with args.results.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    make_plots(rows, args.out or args.results.parent)
    changes = list(paired_changes(rows))
    print("\n".join(changes) if changes else "No measured matched repeats for comparisons.")


if __name__ == "__main__":
    main()
