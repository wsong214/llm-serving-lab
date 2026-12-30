"""Rebuild the self-contained Colab notebook from the current lab sources."""

import base64
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parent
SOURCES = (
    "benchmark.py", "workload.py", "plot_results.py", "trace_analysis.py", "sweep_analysis.py",
    "goodput_analysis.py", "requirements.txt", "requirements-gpu.txt",
)


def build():
    packed = BytesIO()
    with ZipFile(packed, "w", ZIP_DEFLATED) as bundle:
        for name in SOURCES:
            bundle.writestr(ZipInfo(name), (ROOT / name).read_bytes(), compress_type=ZIP_DEFLATED)
    source = base64.b64encode(packed.getvalue()).decode("ascii")
    cells = []

    def markdown(text):
        cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(True)})

    def code(text, *, hide=False):
        text = text.strip()
        compile(text, "<Colab cell>", "exec")
        cells.append({"cell_type": "code", "metadata": {"cellView": "form"} if hide else {},
                      "source": text.splitlines(True), "execution_count": None, "outputs": []})

    markdown("""
# LLM Serving Lab: Noisy Neighbor and Tail Latency

How does adding a small number of long prompts affect short requests, and when does a smaller prefill budget help? I use the original T4 run to examine those questions from the raw traces. The follow-up experiments test whether the result holds across arrival rates and intermediate token budgets.

**Analyze the existing run.** Upload this notebook to Colab and run sections 1–3 with a CPU runtime. When prompted, upload the original `llm-serving-lab-colab.zip`.

**Run a follow-up.** Switch to **Runtime → Change runtime type → T4 GPU**. In section 4, enable the sweep you want and run through section 5. Colab clears the runtime filesystem when switching runtimes, so rerun setup after switching. You can run section 4 independently of the original ZIP analysis.
""")
    code(f"""
# @title Unpack the lab code
import base64
import csv
from datetime import datetime, timezone
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

from IPython.display import Image, display

lab_root = Path(tempfile.mkdtemp(prefix="serving-lab-", dir="/content"))
source_zip = base64.b64decode({source!r})
with ZipFile(BytesIO(source_zip)) as source:
    source.extractall(lab_root)
sys.path.insert(0, str(lab_root))
analysis_out = lab_root / "analysis"
analysis_out.mkdir()
sweep_out = lab_root / "sweeps"
sweep_out.mkdir()
print("Lab files ready.")
""", hide=True)
    markdown("""
## 1. Reproduce the original run from raw data

The archive has a 10-request smoke test and a full experiment at 24 requests/sec. The audit checks request IDs, token counts, arrival schedules, the 90/10 workload, and overlap in the paired probes. It reconstructs the CSV metrics from request traces and NVML samples. The smoke results are used as a pipeline check.
""")
    code("""
# @title Load the original results ZIP and audit the traces
from google.colab import files
from trace_analysis import analyze_archive

archive = Path("/content/llm-serving-lab-colab.zip")
if not archive.is_file():
    uploaded = files.upload()
    archives = [name for name in uploaded if name.lower().endswith(".zip")]
    if len(archives) != 1:
        raise ValueError("Upload one ZIP containing the original smoke/ and full/ directories")
    archive = Path(archives[0])
    archive.write_bytes(uploaded[archives[0]])

audit = analyze_archive(archive, analysis_out)
print(json.dumps(audit, indent=2))
""")
    code("""
# @title Summarize the matched short-request tails and throughput
with (analysis_out / "audited_full_results.csv").open(newline="") as handle:
    audited = list(csv.DictReader(handle))
with (analysis_out / "matched_short_requests.csv").open(newline="") as handle:
    matched = list(csv.DictReader(handle))

def center(rows, key):
    return median(float(row[key]) for row in rows)

for case in ("baseline", "chunked_8192", "chunked_1024"):
    paired = [row for row in matched if row["case"] == case]
    mixed = [row for row in audited if row["case"] == case and row["workload"] == "mixed"]
    reference = sorted(
        (row for row in audited if row["case"] == "baseline" and row["workload"] == "mixed"),
        key=lambda row: int(row["repeat"]),
    )
    mixed.sort(key=lambda row: int(row["repeat"]))
    print(case)
    print(f"  Matched short p99 TTFT   {center(paired, 'short_only_ttft_p99_ms'):.0f} ms alone, "
          f"{center(paired, 'mixed_ttft_p99_ms'):.0f} ms under mixed load")
    print(f"  Mixed-load performance   {center(mixed, 'short_e2e_p99_ms'):.0f} ms short p99 end to end, "
          f"{center(mixed, 'output_tok_s'):.1f} output tokens/s, "
          f"{center(mixed, 'gpu_peak_mib'):.0f} MiB sampled peak")
    ttft_change = median(
        (float(b["short_ttft_p99_ms"]) / float(a["short_ttft_p99_ms"]) - 1) * 100
        for a, b in zip(reference, mixed, strict=True)
    )
    print(f"  Mixed short p99 TTFT vs baseline   {ttft_change:+.1f}% median paired change")
""")
    markdown("""
## 2. See where waiting grows

The two original baseline workloads share the same planned arrivals. Compare the number of dispatched requests awaiting a first token with TTFT over the replay. Both curves come from the client clock. The count includes work waiting at the server and prompts already being processed.
""")
    code("""
# @title Show the first bulk replay
display(Image(filename=str(analysis_out / "arrival_backlog.png")))
""")
    markdown("""
## 3. Look for a pause after the first token

The short request runs alone and then with a 4K neighbor, in randomized pair order. In the example timeline, both short streams start at their own first token. The shaded interval covers dispatch of the long request through its first streamed token. It includes transport, waiting, and prefill. A flat stretch in the short stream shows a gap between client-visible token deliveries.

The example uses the baseline pair closest to the median gap change among trials available across all three settings. The distribution shows the effect across all overlapping pairs and each point is a single paired trial. Maxima use the first 32 decode gaps.
""")
    code("""
# @title Show the decode timeline and the paired gap distribution
for filename in ("decode_timeline.png", "decode_gap_distribution.png"):
    display(Image(filename=str(analysis_out / filename)))
""")
    markdown("""
### Goodput from the follow-up traces

Enable the cell below and upload `follow-up-sweeps.zip` from the GitHub release. Each request passes when both time to first token and mean time per output token meet its class's target. The three target profiles are illustrative. Goodput divides the passing count by the full replay duration, including drain. The CSV also shows the fraction passing within each class. The figure shows medians across repeats for mixed-load runs.
""")
    code("""
# @title Analyze follow-up goodput by request class
RUN_GOODPUT = False  # @param {type:"boolean"}
if RUN_GOODPUT:
    from google.colab import files
    from goodput_analysis import analyze_goodput

    archive = Path("/content/follow-up-sweeps.zip")
    if not archive.is_file():
        uploaded = files.upload()
        if archive.name not in uploaded:
            raise ValueError(f"Upload {archive.name} from the release")
        archive.write_bytes(uploaded[archive.name])
    goodput = analyze_goodput(archive, analysis_out)
    print(f"Wrote {len(goodput)} class and target rows to goodput.csv")
    display(Image(filename=str(analysis_out / "goodput.png")))
""")
    markdown("""
## 4. Run a fresh experiment on one T4

Enable only the jobs you want. A smoke replay runs first. The **load sweep** holds the scheduler settings fixed and replays both workloads at 8, 12, and 24 requests/sec. It runs 16,200 bulk requests at the defaults. The **budget sweep** holds the mixed workload at one rate and compares the off control with four chunked budgets. Use the load plot to choose a rate near the start of substantial backlog. The starting value is 12 requests/sec.

The **matched burst** experiment compares evenly spread and clustered long prompts at 12 requests/sec with chunking off at 8,192 and on at 1,024. Both patterns replay the same prompt multiset at identical scheduled times. In each 50-arrival block, five long prompts are either spaced ten slots apart or placed consecutively near the middle. The order of spread and burst alternates by repeat.

The bulk sweeps omit the separate probe runs. Enable **reference replay** to rerun the original matrix with paired probes. All runs use the same seeds, one server at a time, and a fixed order of server settings. Each repeat alternates the order of the bulk workloads. Timing excludes server startup and warm-up.

Run the setup cell at the top after changing the runtime. Rerun the settings and GPU setup cells after changing switches. Interrupted or unavailable settings remain in the raw output and a sweep plot requires all planned rows.
""")
    code("""
# @title Pick the GPU jobs to run
RUN_LOAD_SWEEP = False  # @param {type:"boolean"}
RUN_BUDGET_SWEEP = False  # @param {type:"boolean"}
RUN_BURST_SWEEP = False  # @param {type:"boolean"}
BURST_RATE = 12  # @param {type:"number"}
RUN_REFERENCE_REPLAY = False  # @param {type:"boolean"}
REQUESTS = 300  # @param {type:"integer"}
REPEATS = 3  # @param {type:"integer"}
BUDGET_RATE = 12  # @param {type:"number"}
LOAD_RATES = (8, 12, 24)
LOAD_BUDGETS = (8192, 1024)
PREFILL_BUDGETS = (8192, 4096, 2048, 1024)
""")
    code("""
# @title Install the pinned GPU environment and run the smoke test
from sweep_analysis import summarize_budgets, summarize_bursts, summarize_load

gpu_jobs = RUN_LOAD_SWEEP or RUN_BUDGET_SWEEP or RUN_REFERENCE_REPLAY or RUN_BURST_SWEEP
smoke_passed = False

def new_run(stage):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    return sweep_out / f"{stage}-{stamp}"

def run_gpu(*args):
    command = [gpu_python, "-u", *map(str, args)]
    with subprocess.Popen(command, cwd=lab_root, env=gpu_env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
        for line in process.stdout:
            print(line, end="", flush=True)
        return process.wait()

def benchmark(folder, *args):
    exit_code = run_gpu("benchmark.py", "--out", folder, *args)
    if exit_code:
        for log in sorted(folder.glob("*.server*.log")):
            print(f"\\n--- {log.name} ---")
            print("\\n".join(log.read_text(errors="replace").splitlines()[-60:]))
        raise RuntimeError(f"Benchmark exited with code {exit_code}. Logs are in {folder}.")

if gpu_jobs:
    subprocess.run(["nvidia-smi", "-L"], check=True)
    uv_path = shutil.which("uv")
    if uv_path is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "uv"], check=True)
        uv = [sys.executable, "-m", "uv"]
    else:
        uv = [uv_path]
    env_dir = lab_root / ".venv"
    gpu_python = str(env_dir / "bin" / "python")
    if not env_dir.exists():
        subprocess.run([*uv, "venv", "--python", "3.12", str(env_dir)], check=True)
    subprocess.run([*uv, "pip", "install", "--python", gpu_python, "-r",
                    str(lab_root / "requirements-gpu.txt")], check=True)
    gpu_env = {**os.environ, "PATH": str(env_dir / "bin") + os.pathsep + os.environ["PATH"],
               "MPLBACKEND": "Agg"}
    smoke = new_run("smoke")
    benchmark(smoke, "--requests", 10, "--rate", 8, "--repeats", 1, "--probe-trials", 2)
    with (smoke / "results.csv").open(newline="") as handle:
        mixed_rows = [row for row in csv.DictReader(handle) if row["workload"] == "mixed"]
    if {row["case"] for row in mixed_rows} != {"baseline", "chunked_8192", "chunked_1024"} or any(
        row["status"] != "measured" or row["requests"] != "10" or row["long_requests"] != "1"
        or row["chunked_effective"] != str(row["case"] != "baseline") for row in mixed_rows
    ):
        raise RuntimeError("The GPU smoke run did not verify the required scheduler modes")
    smoke_passed = True
    print("GPU SMOKE PASSED")
else:
    print("GPU jobs are disabled. The trace analysis can run on a CPU.")
""")
    code("""
# @title Run and plot the load sweep
if RUN_LOAD_SWEEP:
    if not smoke_passed:
        raise RuntimeError("Run the GPU setup and smoke test first")
    load_runs = []
    for rate in LOAD_RATES:
        run = new_run(f"load-{rate:g}rps")
        benchmark(run, "--rate", rate, "--requests", REQUESTS, "--repeats", REPEATS,
                  "--workloads", "short_only", "mixed", "--chunked-budgets", *LOAD_BUDGETS)
        load_runs.append(run)
    summarize_load(load_runs, sweep_out)
    display(Image(filename=str(sweep_out / "load_sweep.png")))
""")
    code("""
# @title Run and plot the prefill-budget sweep
if RUN_BUDGET_SWEEP:
    if not smoke_passed:
        raise RuntimeError("Run the GPU setup and smoke test first")
    budget_run = new_run(f"budget-{BUDGET_RATE:g}rps")
    benchmark(budget_run, "--rate", BUDGET_RATE, "--requests", REQUESTS, "--repeats", REPEATS,
              "--workloads", "mixed", "--chunked-budgets", *PREFILL_BUDGETS)
    summarize_budgets(budget_run, PREFILL_BUDGETS, sweep_out)
    display(Image(filename=str(sweep_out / "budget_sweep.png")))
""")
    code("""
# @title Compare matched spread and burst workloads
if RUN_BURST_SWEEP:
    if not smoke_passed:
        raise RuntimeError("Run the GPU setup and smoke test first")
    burst_run = new_run(f"burst-{BURST_RATE:g}rps")
    benchmark(burst_run, "--rate", BURST_RATE, "--requests", REQUESTS, "--repeats", REPEATS,
              "--workloads", "long_spread", "long_burst", "--chunked-budgets", 1024)
    changes = summarize_bursts(burst_run, burst_run)
    for case in ("baseline", "chunked_1024"):
        deltas = [row["short_ttft_p99_ms_burst_minus_spread"] for row in changes if row["case"] == case]
        print(f"{case}: median burst-minus-spread short p99 TTFT {median(deltas):+.0f} ms")
    print(f"Paired results saved in {burst_run.name}/burst_paired_changes.csv")
""")
    code("""
# @title Optionally replay the original 24 requests/sec experiment with probes
if RUN_REFERENCE_REPLAY:
    if not smoke_passed:
        raise RuntimeError("Run the GPU setup and smoke test first")
    reference = new_run("reference-24rps")
    benchmark(reference)
    if run_gpu("plot_results.py", reference / "results.csv"):
        raise RuntimeError(f"Plotting failed for {reference}")
    for filename in ("tail_latency.png", "decode_throughput.png"):
        display(Image(filename=str(reference / filename)))
""")
    markdown("""
## 5. Download outputs

The export keeps the new CPU analysis and any GPU sweeps in separate directories. It includes the completed raw files and server logs if a sweep stopped partway through. The original archive remains the source for the first experiment.
""")
    code("""
# @title Download analysis and any new runs
from google.colab import files

outputs = sorted(path for folder in (analysis_out, sweep_out)
                 for path in folder.rglob("*") if path.is_file())
if not outputs:
    raise RuntimeError("Run the analysis or a GPU job before exporting")
destination = lab_root / "llm-serving-lab-analysis-and-sweeps.zip"
with ZipFile(destination, "w", ZIP_DEFLATED) as bundle:
    for path in outputs:
        bundle.write(path, path.relative_to(lab_root))
files.download(str(destination))
""")
    return {
        "nbformat": 4, "nbformat_minor": 0,
        "metadata": {"colab": {"name": "LLM Serving Lab Colab.ipynb"},
                     "kernelspec": {"name": "python3", "display_name": "Python 3"}},
        "cells": cells,
    }


if __name__ == "__main__":
    (ROOT / "LLM Serving Lab Colab.ipynb").write_text(json.dumps(build(), indent=1) + "\n")
