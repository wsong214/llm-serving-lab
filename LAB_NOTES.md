# Lab notes

I wanted to see what happened when a few long prompts shared a GPU with a stream of short ones. My first run at 24 requests/sec built up a queue even with short prompts alone. I kept that run, added a paired probe for decode stalls, and repeated the experiment at lighter loads. I also tried intermediate prefill budgets near the point where the mixed workload started to back up.

## Setup

I used Qwen2.5-0.5B-Instruct and vLLM 0.11.2 on one Colab Tesla T4, with FP16, eager execution, the FlashInfer attention backend, and prefix caching disabled. In the bulk replays, the short prompts were 128 tokens, the long prompts were 4,096 tokens, and each response generated 64 tokens. I reused the seeded arrivals and swapped exactly 30 of the 300 short prompts for long ones in each mixed replay. I ran each condition three times.

The follow-up session completed 26,160 bulk requests, including the successful smoke test and the 24 requests/sec reference replay, with zero request errors. I checked the effective scheduler settings and recomputed the results from the recorded token events and memory samples. The smoke test was a pipeline check and is excluded from the comparisons below. [Load sweep CSV](results/load_sweep_results.csv) · [Budget sweep CSV](results/budget_sweep_results.csv)

## When the long requests started to hurt

I compared the 8,192-token budget with chunking off or on, and a 1,024-token budget with chunking on. The table shows medians of the three repeat-level short-request p99 TTFT values.

| Offered requests/sec | Off, short only | Off, mixed | On at 1,024, mixed |
|---:|---:|---:|---:|
| 8 | 0.11 s | 0.43 s | 0.47 s |
| 12 | 0.67 s | 2.58 s | 1.71 s |
| 24 | 6.13 s | 12.39 s | 9.70 s |

At 8 requests/sec, the 1,024-token budget improved short p99 end-to-end latency in all three repeats, but TTFT improved in only one. At 12 requests/sec, the mixed baseline took a median 3.19 s to drain after the last scheduled arrival, compared with 1.47 s for short-only. The smaller budget brought mixed drain time down to 1.53 s. At 24 requests/sec, both workloads built a backlog. For the mixed workload, median output throughput went from 732 to 799 tokens/sec with the smaller budget, and both short-latency tails improved in every repeat. Turning on chunking alone at 8,192 had a smaller effect at that rate. [Load sweep plot](results/load_sweep.png)

## Which budget helped at 12 requests/sec?

I ran a separate mixed-only sweep at 12 requests/sec. The table gives medians across three fresh repeats.

| Chunking | Batched-token budget | Short p99 TTFT | Short p99 end to end | Long p95 TTFT | Output tokens/sec |
|---|---:|---:|---:|---:|---:|
| Off | 8,192 | 1.85 s | 4.25 s | 1.64 s | 715.5 |
| On | 8,192 | 2.43 s | 4.33 s | 2.22 s | 695.3 |
| On | 4,096 | 1.88 s | 4.14 s | 1.78 s | 684.9 |
| On | 2,048 | 1.91 s | 4.44 s | 1.79 s | 714.3 |
| On | 1,024 | 1.19 s | 3.59 s | 1.16 s | 715.3 |

The 1,024-token setting gave the best median short and long latency in this sweep, with about the same output throughput as the off control. It improved short p99 TTFT in two repeats and was 5.6% slower in the third. Sampled device memory across both sweeps peaked between 11.3 and 11.7 GiB. The readings include vLLM's reserved KV cache. [Budget sweep plot](results/budget_sweep.png)

## Did a short request pause during decode?

For each probe, I ran the same short prompt alone and with a 4K request dispatched immediately after its first token. I compared the largest of the first 32 gaps between token-bearing events. In the follow-up reference replay, the median repeat-level max gap with the long neighbor fell from **222 ms to 66 ms** when I switched from the off control to the 1,024-token budget. The original run showed **199 ms to 61 ms**. The trace shows a plateau after the short request had already begun generating, which helps separate that pause from waiting for the first token. The long request’s dispatch-to-first-token window also includes transport and queueing, so the evidence is for a client-visible pause. [Decode timeline](results/trace-analysis/decode_timeline.png) · [Paired gap distribution](results/trace-analysis/decode_gap_distribution.png)

## How many requests met both latency targets?

I reused the archived load, budget, and reference traces to measure goodput for short and long requests separately. The interactive profile sets TTFT limits of 1,000 ms for short requests and 2,000 ms for long requests, with a 40 ms mean time per output token limit for both. Goodput counts requests that meet both limits and divides by the full replay duration, including drain. These limits are illustrative, and the CSV includes tighter and more relaxed profiles.

| Mixed load, requests/sec | Short goodput, off → 1,024 | Long goodput, off → 1,024 |
|---:|---:|---:|
| 8 | 5.95 → 6.70 | 0.60 → 0.74 |
| 12 | 3.47 → 6.78 | 0.50 → 0.82 |
| 24 | 1.47 → 0.76 | 0.19 → 0.21 |

These are median passing requests/sec across three repeats. At 24 requests/sec, the 1,024-token setting improved short p99 TTFT and output tokens/sec, yet fewer short requests per second met both interactive limits. I’d use the joint target to judge how much of the completed work was useful to an interactive client. [Goodput figure](results/goodput.png) · [Per-repeat CSV](results/goodput.csv)

## What changed when long prompts arrived in bursts?

I switched to Modal for these runs. Each spread–burst pair used the same 300 prompts and scheduled arrivals at 12 requests/sec, with the same 90/10 mix. In blocks of 50 arrivals, I either spaced the five long prompts ten slots apart or placed them consecutively near the middle. I repeated each pair across three seeds. Each Modal session completed all 12 replays and 3,600 requests with zero request errors.

| Modal session and configuration | Short p99 TTFT, spread → burst | Burst short p99 end to end | Burst p95 largest short token gap | Burst peak awaiting first token |
|---|---:|---:|---:|---:|
| 8,192 control session, chunking off | 193 → 393 ms | 2,005 ms | 212 ms | 10 |
| 8,192 control session, chunking on | 198 → 676 ms | 1,976 ms | 352 ms | 14 |
| 1,024 session, chunking off at 8,192 | 188 → 375 ms | 1,958 ms | 202 ms | 10 |
| 1,024 session, chunking on at 1,024 | 224 → 753 ms | 1,874 ms | 55 ms | 14 |

The table shows medians across repeats. Clustering worsened short p99 TTFT in every paired replay. In the same-session 8,192-token control, enabling chunking added 198–286 ms to short p99 TTFT under bursts and increased the streaming gap in every repeat. Short p99 end-to-end latency still fell by 13–131 ms. That distinction mattered here because first-token latency and the rest of the response moved in different directions.

The 1,024-token configuration had the smallest observed streaming gaps and the slowest short p99 first token under bursts. The two chunked budgets ran in different sessions, each with its own off control, so I treat their comparison as evidence consistent with a budget effect. The gap is client-observed, and peak awaiting first token counts requests from dispatch through first token. I did not record individual GPU scheduler steps. The results apply to these three seeds, a synthetic workload, and one model on a T4. [Modal trace archives](https://github.com/wsong214/llm-serving-lab/releases/tag/v1.1.0)
