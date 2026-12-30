# LLM Serving Lab: Noisy Neighbor and Tail Latency

When 10% of requests bring a 4,096-token prompt, how much slower do the short requests get? I set up this lab to check whether a long prefill interrupts a short request that is already decoding, and whether chunked prefill recovers the short-request tail at a cost in output throughput.

I used [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), vLLM 0.11.2, and one Colab Tesla T4. I started at 24 requests/sec, then added a load sweep and a separate batch-budget sweep after seeing that the first run built a backlog.

## What I found

| Offered requests/sec | Mixed short p99 TTFT, chunking off | Mixed short p99 TTFT, chunking on at 1,024 | Output tokens/sec, off → 1,024 |
|---:|---:|---:|---:|
| 8 | 0.43 s | 0.47 s | 487 → 487 |
| 12 | 2.58 s | 1.71 s | 702 → 715 |
| 24 | 12.39 s | 9.70 s | 732 → 799 |

These are medians across three repeats. The smaller budget helped both short-request tails across all three repeats at 12 and 24 requests/sec in the load sweep. At 8, its TTFT effect was mixed and the end-to-end tail improved in all three repeats. In the 24 requests/sec reference replay, it reduced the median maximum decode gap with a long neighbor from 222 ms to 66 ms. The separate budget sweep describes the variation at 12 requests/sec and compares the intermediate settings. [Lab notes](LAB_NOTES.md) · [Load sweep](results/load_sweep.png) · [Budget sweep](results/budget_sweep.png)

In the goodput analysis, a request counts only if it meets both its first-token and mean output-token latency targets. Under the illustrative interactive targets at 12 requests/sec, the 1,024-token configuration raised median short-request goodput from **3.47 to 6.78 requests/sec** and long-request goodput from **0.50 to 0.82 requests/sec**. At 24 requests/sec, short-request goodput fell from **1.47 to 0.76 requests/sec** even as short p99 TTFT improved. [Goodput figure](results/goodput.png) · [Per-repeat CSV](results/goodput.csv)

I then held the arrival times and prompt mix fixed and moved the long prompts into bursts at 12 requests/sec. Throughput stayed near 727–729 output tokens/sec, but short requests waited longer for their first token. In the same-session 8,192-token control, turning chunking on raised burst short p99 TTFT from **393 to 676 ms** and the p95 of each short request’s largest token gap from **212 to 352 ms**. The earlier 1,024-token run had a much smaller gap, **55 ms**, and a slower p99 first token, **753 ms**. The two Modal runs used separate T4 sessions. [Lab notes](LAB_NOTES.md#what-changed-when-long-prompts-arrived-in-bursts) · [Raw traces](https://github.com/wsong214/llm-serving-lab/releases/tag/v1.1.0)

## Run in Google Colab

1. Open [Google Colab](https://colab.research.google.com/) and upload [LLM Serving Lab Colab.ipynb](LLM%20Serving%20Lab%20Colab.ipynb). Run the setup and analysis cells on a CPU runtime. Download `llm-serving-lab-colab.zip` from the [release assets](https://github.com/wsong214/llm-serving-lab/releases/tag/v1.0.0) and upload it when prompted.
2. For fresh measurements, select **Runtime → Change runtime type → T4 GPU** and rerun setup. In section 4, enable the load sweep, the budget sweep, or the original replay with probes. The notebook installs the GPU dependencies, runs a smoke test, and starts the selected jobs after it passes.
3. Download the new ZIP in section 5. The `analysis/` directory contains the audited original results and trace plots. The `sweeps/` directory contains any fresh runs, their settings and traces, and plots from completed sweeps.

The load sweep covers 8, 12, and 24 requests/sec. It compares short-only and mixed workloads for the original three scheduler settings. The mixed-only budget sweep defaults to 12 requests/sec and compares the off control with chunked budgets of 1,024, 2,048, 4,096, and 8,192 tokens. The rate controls are in the notebook. To refresh the notebook after editing the Python sources, run `python build_colab.py`.

The original run also has a [decode timeline](results/trace-analysis/decode_timeline.png), [paired gap distribution](results/trace-analysis/decode_gap_distribution.png), and [arrival backlog plot](results/trace-analysis/arrival_backlog.png) generated directly from the downloaded traces.

## Run on one GPU

Use Python 3.12 on x86-64 Linux with an NVIDIA GPU and a driver compatible with CUDA 12.8. The first run downloads the pinned model revision from Hugging Face. Use an otherwise idle GPU so the device-wide memory samples describe this experiment. Point `--gpu` at a physical NVML index or a GPU UUID from `nvidia-smi -L`. The runner uses a loopback-only server and reads its effective settings from vLLM's development endpoint.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-gpu.txt

# Check server startup, genuine 4K requests, and trace collection.
python benchmark.py --out runs/smoke --requests 10 --repeats 1 --probe-trials 2 --rate 8

# Default experiment. Use a new output directory for every run.
python benchmark.py --out runs/main --gpu 0
python plot_results.py runs/main/results.csv
```

The default run uses 300 requests per workload, three repeats, 12 probe pairs per repeat, and a mean offered rate of 24 requests/sec. The same seeded arrival schedule is replayed across workloads and settings within each repeat. If the offered rate is far below capacity or the server stays backlogged, choose a second rate and rerun the whole matrix in a separate directory. Read `client_lag_p99_ms` alongside latency to see whether the client kept up with the schedule. The smoke run checks the pipeline and has too few requests for tail comparisons.

### Scheduler settings

| Case | Chunked prefill | Max batched tokens | Max sequences |
|---|---|---:|---:|
| Baseline | Off | 8192 | 32 |
| Same token budget | On | 8192 | 32 |
| Smaller token budget | On | 1024 | 32 |
| Fallback when the toggle is unavailable | Same effective setting as baseline | 8192 | 8 |

The first two cases isolate the toggle. The third tests a smaller per-step token budget that requires a 4K prompt to be split. The baseline budget can fit a full long prefill. The runner checks CLI support and reads back the effective setting. If the installed stack cannot run both modes, the unavailable cases are labeled in the CSV and the sequence-cap comparison uses the same effective chunking mode as the baseline. Startup errors unrelated to chunked prefill stop the run and are logged. [vLLM scheduler configuration](https://docs.vllm.ai/en/v0.11.2/api/vllm/config/scheduler/)

## What gets measured

- **Bulk replay.** The control sends 100% 128-token prompts. The mixed stream replaces exactly 10% of them with 4,096-token prompts. Each request generates 64 tokens. Requests are sent on a seeded open-loop schedule. Prefix caching is disabled and the server runs in eager mode for all settings.
- **Latency.** TTFT runs from client dispatch to the first streamed token ID. End-to-end runs from dispatch through the stream's `[DONE]` marker. The CSV reports p50, p95, and p99 separately for short and long requests. The short-request gap metric is the p95 across requests of their largest gap between token-bearing stream events.
- **Decode probe.** In each pair, a short prompt generates 128 tokens once alone and once with a 4K request launched as soon as the client sees its first token. Trial order is balanced where possible and shuffled. The probe compares the largest gap among the first 32 decode gaps and checks which gaps intersect the long request's dispatch-to-first-token window. The CSV records the number of pairs with overlap, the median paired gap change, and the median maximum overlapping gap. These are client-visible pauses. The long request's TTFT window includes queueing and transport, and a stream event may contain several tokens.
- **Throughput and memory.** Output tokens/sec uses verified output IDs divided by arrival-to-drain wall time for the whole replay. Total tokens/sec includes prompt tokens and is sensitive to the workload's input lengths. GPU memory is device-wide NVML usage in MiB, sampled before the workload, every 100 ms during replay, and after drain. The idle reading already includes the loaded model and vLLM's reserved cache. Brief peaks between samples can be missed.

The runner saves `results.csv`, request and probe traces, memory samples, effective server configs, and logs under `--out`. A repeat with failed or truncated requests is marked incomplete and excluded from throughput and latency comparisons. Probe rows also record failures and lack of observed overlap.

## Read the plots

- [Tail latency](results/tail_latency.png) compares short-request p99 TTFT and end-to-end latency under the two offered workloads. Circles are individual repeats. Diamonds are medians of the repeat-level values.
- [Decode stalls and throughput](results/decode_throughput.png) compares the probe's short-alone and long-arrival gaps, then shows mixed-load output tokens/sec. A smaller gap with flat throughput can occur at a rate the server already sustains. The plot script prints percent changes across matching repeats for the mixed-load penalty and scheduler comparisons.

The [reference replay CSV](results/results.csv) and these two plots are from the follow-up T4 run at 24 requests/sec. The [load sweep CSV](results/load_sweep_results.csv) and [budget sweep CSV](results/budget_sweep_results.csv) contain every repeat, including per-class p50/p95/p99, throughput, and sampled memory. The trace-analysis figures use the original run, included in the release archive so the CPU notebook can rebuild them.

## Test without a GPU

```bash
python -m pip install -r requirements-test.txt
python -m pytest -q
```

## Reproduce the published follow-up analysis

Download [follow-up-sweeps.zip](https://github.com/wsong214/llm-serving-lab/releases/download/v1.0.0/follow-up-sweeps.zip) from the release and extract it in the repository root. The archive contains the raw request and memory traces, effective scheduler settings, run metadata, and per-run result CSVs for the load sweep, budget sweep, reference replay, and successful smoke run. The GPU UUID has been replaced with a shared session label and machine-local output paths have been removed from the metadata.

Install the CPU dependencies and regenerate the sweep summaries and figures from the extracted run folders.

```bash
python -m pip install -r requirements.txt
python - <<'PY'
from pathlib import Path
from sweep_analysis import summarize_budgets, summarize_load

sweeps = Path("sweeps")
output = Path("reproduced")
output.mkdir(exist_ok=True)
load_runs = [next(sweeps.glob(f"load-{rate}rps-*")) for rate in (8, 12, 24)]
budget_run = next(sweeps.glob("budget-12rps-*"))
summarize_load(load_runs, output)
summarize_budgets(budget_run, (8192, 4096, 2048, 1024), output)
PY
```

The regenerated CSVs and plots appear in `reproduced/`. The summarizer checks the recorded run matrix, request counts, completion status, and settings and computes drain time from the raw traces. The original run's release archive supports the notebook's detailed token-event audit.

### Goodput and matched bursts

[Goodput results](results/goodput.csv) and the [goodput figure](results/goodput.png) use the archived follow-up traces. Run `python goodput_analysis.py follow-up-sweeps.zip --out reproduced` to regenerate them on a CPU, or enable the goodput cell in Colab and upload the archive. The CSV reports short and long requests separately across three illustrative target profiles. A request passes when both TTFT and mean time per output token are within target. Mean time per output token is the time from the first to the last streamed output token divided by the number of generated tokens minus one. Goodput divides passing requests by the whole replay duration, including drain. The within-class attainment column helps compare the two classes despite their different shares of the workload.

On a Colab T4, enable `RUN_BURST_SWEEP` in section 4, run the GPU setup and smoke test, and run **Compare matched spread and burst workloads**. The defaults use three repeats of 300 requests at 12 requests/sec. Both patterns keep the same arrival times and prompts. In each block of 50 arrivals, the five long prompts are either spaced ten slots apart or grouped consecutively. The notebook compares chunking off at 8,192 tokens with chunking on at 1,024 and exports per-run metrics and paired burst-minus-spread differences. The backlog metric counts dispatched requests still awaiting their first token at the client.

## Run the matched burst experiment on Modal

With Modal configured and a Modal Secret named `huggingface-secret`, run:

```bash
modal run modal_burst.py
```

The script requests one T4 and runs three repeats of 300 requests at 12 requests/sec. It saves `modal-burst-results.zip` locally with request traces, effective server settings, logs, and `burst_paired_changes.csv`. The image includes the CUDA compiler and pinned benchmark requirements so FlashInfer can compile kernels at server startup. The `huggingface-secret` secret is attached to the container using its existing environment variables.

To use a different size or output path:

```bash
modal run modal_burst.py --requests 300 --repeats 3 --rate 12 --output burst-run-2.zip
```

For the fixed-budget comparison of chunking off and on at 8,192 tokens:

```bash
modal run modal_burst.py --chunked-budget 8192 --output modal-burst-results-8k.zip
```

Use a fresh output filename for each run. The script saves completed artifacts when the benchmark reports an error. Modal logs show image setup and benchmark progress.

### Reproduce the Modal burst summaries

Download the two Modal trace archives from the [v1.1.0 release](https://github.com/wsong214/llm-serving-lab/releases/tag/v1.1.0) and extract them to separate directories. Both contain a `burst/` run folder. With the CPU requirements installed, regenerate the per-repeat CSV and the paired burst-minus-spread CSV for each archive.

```bash
unzip modal-burst-1024-traces.zip -d reproduced/modal-1024
unzip modal-burst-8192-traces.zip -d reproduced/modal-8192
python - <<'PY'
from pathlib import Path
from sweep_analysis import summarize_bursts

for budget in (1024, 8192):
    root = Path("reproduced") / f"modal-{budget}"
    summarize_bursts(root / "burst", root, chunked_budget=budget)
PY
```

The archives include request and memory traces, recorded scheduler settings, and CSVs. They use anonymized session labels and omit startup logs and machine-local output paths.
