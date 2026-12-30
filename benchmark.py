"""Run the noisy-neighbor experiment on one Linux NVIDIA GPU."""

import argparse
import asyncio
from contextlib import asynccontextmanager, contextmanager, suppress
import csv
from dataclasses import asdict, dataclass, is_dataclass
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import signal
import socket
import subprocess
import sys
from time import perf_counter

import httpx

from workload import (
    BURST_WORKLOADS, LONG, MODEL, REVISION, SHORT, Request, make_burst_workloads,
    make_prompt, make_workloads, probe, replay, token_pool,
)


@dataclass(frozen=True)
class Case:
    name: str
    chunked: bool | None
    tokens: int
    seqs: int


BASELINE = Case("baseline", False, 8192, 32)
CHUNKED = (Case("chunked_8192", True, 8192, 32), Case("chunked_1024", True, 1024, 32))
FALLBACK = Case("limited_seqs", None, 8192, 8)
WORKLOADS = ("short_only", "mixed", "probe")
FIELDS = (
    "case", "workload", "repeat", "seed", "status", "note", "chunked_requested", "chunked_effective",
    "max_batched_tokens", "max_seqs", "request_rate", "requests", "ok", "errors", "long_requests",
    "short_n", "duration_s", "output_tok_s", "total_tok_s", "gpu_idle_mib", "gpu_peak_mib",
    "gpu_samples", "client_lag_p99_ms", "short_ttft_p50_ms", "short_ttft_p95_ms",
    "short_ttft_p99_ms", "short_e2e_p50_ms", "short_e2e_p95_ms", "short_e2e_p99_ms",
    "short_max_gap_p95_ms", "long_n", "long_ttft_p50_ms", "long_ttft_p95_ms",
    "long_ttft_p99_ms", "long_e2e_p50_ms", "long_e2e_p95_ms", "long_e2e_p99_ms",
    "probe_pairs", "probe_overlaps", "probe_failures", "probe_control_gap_p50_ms",
    "probe_treatment_gap_p50_ms", "probe_paired_delta_p50_ms", "probe_overlap_gap_p50_ms",
)


def quantile(values, fraction):
    values = sorted(values)
    if not values:
        return None
    position = (len(values) - 1) * fraction
    low, high = math.floor(position), math.ceil(position)
    return values[low] + (values[high] - values[low]) * (position - low)


def make_rows(args, cases, workloads=WORKLOADS):
    return [
        {
            "case": case.name, "workload": workload, "repeat": repeat,
            "seed": args.seed + repeat - 1, "status": "not yet measured",
            "chunked_requested": case.chunked, "max_batched_tokens": case.tokens,
            "max_seqs": case.seqs,
            "request_rate": args.rate if workload != "probe" else None,
        }
        for case in cases
        for repeat in range(1, args.repeats + 1)
        for workload in workloads
    ]


def save_csv(path, rows):
    scratch = path.with_suffix(".tmp")
    with scratch.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    scratch.replace(path)


def save_raw(path, records):
    def dataclass_to_dict(item):
        if is_dataclass(item):
            return asdict(item)
        raise TypeError(f"Cannot serialize {type(item).__name__}")

    with path.open("w") as handle:
        for item in records:
            handle.write(json.dumps(item, default=dataclass_to_dict) + "\n")


def bulk_metrics(start, traces, samples, expected_requests):
    good = [trace for trace in traces if not trace.error]
    metrics = {
        "requests": len(traces), "ok": len(good), "errors": len(traces) - len(good),
        "long_requests": sum(trace.kind == "long" for trace in traces),
        "short_n": sum(trace.kind == "short" for trace in good),
        "long_n": sum(trace.kind == "long" for trace in good),
        "gpu_idle_mib": samples[0], "gpu_peak_mib": max(samples), "gpu_samples": len(samples),
    }
    if len(good) != expected_requests or len(traces) != expected_requests:
        return {**metrics, "status": "incomplete", "note": "request failures or incomplete batch; see traces"}
    duration = max(trace.done_s for trace in good) - start
    metrics.update(
        status="measured", duration_s=duration,
        output_tok_s=sum(trace.output_tokens for trace in good) / duration,
        total_tok_s=sum(trace.output_tokens + trace.prompt_tokens for trace in good) / duration,
        client_lag_p99_ms=quantile([(t.sent_s - t.scheduled_s) * 1000 for t in good], .99),
    )
    for kind in ("short", "long"):
        group = [trace for trace in good if trace.kind == kind]
        ttft = [(trace.token_events[0][0] - trace.sent_s) * 1000 for trace in group]
        e2e = [(trace.done_s - trace.sent_s) * 1000 for trace in group]
        for pct in (50, 95, 99):
            metrics[f"{kind}_ttft_p{pct}_ms"] = quantile(ttft, pct / 100)
            metrics[f"{kind}_e2e_p{pct}_ms"] = quantile(e2e, pct / 100)
    metrics["short_max_gap_p95_ms"] = quantile(
        [max(trace.gaps_ms) for trace in good if trace.kind == "short" and trace.gaps_ms], .95
    )
    return metrics


def summarize_probe(records):
    overlapped = [trial for trial in records if trial["status"] == "measured"]
    valid = [trial for trial in records if trial["status"] != "incomplete"]
    failures = len(records) - len(valid)
    status = "incomplete"
    note = "one or more probe streams were incomplete; see traces"
    if not failures:
        status = "measured" if overlapped else "no overlap"
        note = "" if overlapped else "no early decode gaps overlapped a long TTFT window"
    return {
        "status": status, "note": note, "probe_pairs": len(records),
        "probe_overlaps": len(overlapped), "probe_failures": failures,
        "probe_control_gap_p50_ms": quantile([r["control_max_gap_ms"] for r in valid], .5),
        "probe_treatment_gap_p50_ms": quantile([r["treatment_max_gap_ms"] for r in valid], .5),
        "probe_paired_delta_p50_ms": quantile(
            [r["treatment_max_gap_ms"] - r["control_max_gap_ms"] for r in overlapped], .5
        ),
        "probe_overlap_gap_p50_ms": quantile([r["overlap_max_gap_ms"] for r in overlapped], .5),
    }


class GPU:
    def __init__(self, nvml, device):
        self.nvml = nvml
        self.handle = (
            nvml.nvmlDeviceGetHandleByIndex(int(device))
            if device.isdecimal()
            else nvml.nvmlDeviceGetHandleByUUID(device)
        )
        self.index = nvml.nvmlDeviceGetIndex(self.handle)
        self.uuid = nvml.nvmlDeviceGetUUID(self.handle)
        self.name = nvml.nvmlDeviceGetName(self.handle)
        self.total_mib = nvml.nvmlDeviceGetMemoryInfo(self.handle).total / 2**20

    def used_mib(self):
        return self.nvml.nvmlDeviceGetMemoryInfo(self.handle).used / 2**20

    def vllm_env(self):
        # vLLM 0.11.2 parses CUDA_VISIBLE_DEVICES entries as integer NVML indices.
        return {
            **os.environ,
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "CUDA_VISIBLE_DEVICES": str(self.index),
            "MPLBACKEND": "Agg",
        }

    @asynccontextmanager
    async def sample(self):
        samples = [self.used_mib()]

        async def poll():
            while True:
                await asyncio.sleep(.1)
                samples.append(self.used_mib())

        polling = asyncio.create_task(poll())
        try:
            yield samples
        finally:
            polling.cancel()
            with suppress(asyncio.CancelledError):
                await polling
            samples.append(self.used_mib())


def find_chunk_flags(help_text):
    flags = set(re.findall(r"--[\w-]+", help_text))
    enable = "--enable-chunked-prefill"
    for disable in ("--no-enable-chunked-prefill", "--disable-chunked-prefill"):
        if enable in flags and disable in flags:
            return {True: enable, False: disable}
    return {}


def server_command(executable, port, case, flag, utilization):
    cmd = [
        executable, "serve", MODEL, "--revision", REVISION, "--tokenizer-revision", REVISION,
        "--host", "127.0.0.1", "--port", str(port),
        "--max-model-len", "4608", "--dtype", "float16", "--tensor-parallel-size", "1",
        "--gpu-memory-utilization", str(utilization), "--no-enable-prefix-caching",
        "--max-num-batched-tokens", str(case.tokens), "--max-num-seqs", str(case.seqs),
        "--generation-config", "vllm", "--enforce-eager", "--stream-interval", "1",
    ]
    if flag:
        cmd.append(flag)
    return cmd


@contextmanager
def serve(executable, case, flag, gpu, args, run_dir):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    cmd = server_command(executable, port, case, flag, args.gpu_utilization)
    env = {**gpu.vllm_env(), "VLLM_SERVER_DEV_MODE": "1"}
    log_path = run_dir / f"{case.name}.server.log"
    with log_path.open("w") as log:
        print(json.dumps(cmd), file=log, flush=True)
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)
        try:
            yield proc, port, log_path
        finally:
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGTERM)
            with suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=8)
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=5)


class ServerStartupError(RuntimeError):
    pass


async def ready(client, proc, log_path, timeout):
    deadline = perf_counter() + timeout
    while perf_counter() < deadline:
        if proc.poll() is not None:
            raise ServerStartupError(f"vLLM exited with code {proc.returncode}; see {log_path}")
        try:
            if (await client.get("/health", timeout=1)).is_success:
                return
        except httpx.RequestError:
            pass
        await asyncio.sleep(.5)
    raise ServerStartupError(f"vLLM did not become healthy within {timeout}s; see {log_path}")


def explicitly_unsupported_chunking(log):
    for line in log.lower().splitlines():
        if re.search(r"chunked[ _-]prefill", line) and re.search(
            r"(?:not supported|unsupported|not available|unrecognized arguments|no such option)", line
        ):
            return True
    return False


async def effective_settings(client, case):
    response = await client.get("/server_info", params={"config_format": "json"})
    response.raise_for_status()
    config = response.json()["vllm_config"]
    scheduler = config["scheduler_config"]
    expected = {"max_num_batched_tokens": case.tokens, "max_num_seqs": case.seqs,
                "stream_interval": 1}
    for field, value in expected.items():
        if scheduler[field] != value:
            raise RuntimeError(f"server reports {field}={scheduler[field]}, expected {value}")
    if config["cache_config"]["enable_prefix_caching"] is not False:
        raise RuntimeError("server did not disable prefix caching")
    if not isinstance(scheduler["enable_chunked_prefill"], bool):
        raise RuntimeError("server did not report a boolean chunked prefill setting")
    return config


async def warm_up(client, seed, pool):
    rng = random.Random(seed)
    for step in range(2):
        requests = [
            Request(index, 0, make_prompt(rng, pool, LONG if index == 0 else SHORT))
            for index in range(8)
        ]
        _, traces = await replay(client, requests)
        for trace in traces:
            if trace.error:
                raise RuntimeError(f"warm-up {step + 1} failed: {trace.error}")


async def run_case(case, rows, args, gpu, executable, flags, baseline_mode=None):
    flag = flags.get(case.chunked)
    if case == FALLBACK and baseline_mode is not None:
        flag = flags.get(baseline_mode)
    targets = [r for r in rows if r["case"] == case.name]
    print(f"Starting {case.name}", flush=True)
    with serve(executable, case, flag, gpu, args, args.out) as (proc, port, log_path):
        limits = httpx.Limits(max_connections=None, max_keepalive_connections=64)
        async with httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{port}", timeout=120, limits=limits, trust_env=False,
        ) as client:
            try:
                await ready(client, proc, log_path, args.startup_timeout)
            except ServerStartupError:
                if flag and explicitly_unsupported_chunking(log_path.read_text()):
                    log_path.rename(log_path.with_suffix(".rejected.log"))
                    if case.chunked is True:
                        mark(rows, case, "unavailable", "server rejected chunked prefill; see rejected log")
                        return None
                    if case == BASELINE:
                        return None
                raise
            config = await effective_settings(client, case)
            (args.out / f"{case.name}.config.json").write_text(json.dumps(config, indent=2) + "\n")
            enabled = config["scheduler_config"]["enable_chunked_prefill"]
            for row in targets:
                row["chunked_effective"] = enabled
                row["chunked_requested"] = case.chunked if flag else None
            if case.chunked is True and not enabled:
                mark(rows, case, "unavailable", "server did not enable chunked prefill")
                return None
            if case == FALLBACK and enabled != baseline_mode:
                raise RuntimeError("sequence-limit fallback changed effective chunking")
            if case == FALLBACK:
                for row in targets:
                    row["chunked_requested"] = baseline_mode if flag else None
            pool = await token_pool(client)
            await warm_up(client, args.seed, pool)
            for repeat in range(1, args.repeats + 1):
                repeat_rows = {r["workload"]: r for r in targets if r["repeat"] == repeat}
                seed = args.seed + repeat - 1
                order = ("short_only", "mixed", *BURST_WORKLOADS)
                if repeat % 2 == 0:
                    order = order[::-1]
                bulk = [name for name in order if name in repeat_rows]
                workloads = make_workloads(args.requests, args.rate, seed, pool) if bulk else {}
                if any(name in BURST_WORKLOADS for name in bulk):
                    workloads.update(make_burst_workloads(workloads["mixed"]))
                for name in bulk:
                    async with gpu.sample() as memory:
                        start, traces = await replay(client, workloads[name])
                    metrics = bulk_metrics(start, traces, memory, args.requests)
                    save_raw(args.out / f"{case.name}.{name}.{repeat}.jsonl", traces)
                    save_raw(args.out / f"{case.name}.{name}.{repeat}.memory.jsonl", memory)
                    repeat_rows[name].update(metrics)
                    save_csv(args.out / "results.csv", rows)
                    print(f"  repeat {repeat} {name}: {metrics['status']}", flush=True)
                if "probe" in repeat_rows:
                    trials = await probe(client, seed, args.probe_trials, pool)
                    save_raw(args.out / f"{case.name}.probe.{repeat}.jsonl", trials)
                    repeat_rows["probe"].update(summarize_probe(trials))
                    save_csv(args.out / "results.csv", rows)
            return enabled


def mark(rows, case, status, note):
    for row in rows:
        if row["case"] == case.name and row["status"] == "not yet measured":
            row.update(status=status, note=note)


async def experiment(args, rows, gpu, executable, flags, chunked_cases=CHUNKED, workloads=WORKLOADS):
    baseline_mode = await run_case(BASELINE, rows, args, gpu, executable, flags)
    toggle_rejected = baseline_mode is None
    if toggle_rejected:
        flags = {}
        baseline_mode = await run_case(BASELINE, rows, args, gpu, executable, flags)
    if flags and baseline_mode is False:
        for case in chunked_cases:
            enabled = await run_case(case, rows, args, gpu, executable, flags)
            if enabled is None:
                break
        else:
            return
    if toggle_rejected:
        note = "server rejected the off toggle"
    elif not flags:
        note = "installed CLI lacks a two-way chunking toggle"
    elif baseline_mode:
        note = "server kept chunked prefill on for the off control"
    else:
        note = "one or more chunked settings could not be enabled"
    print(f"Chunking sweep limited: {note}. Running the sequence-cap comparison.", flush=True)
    for case in chunked_cases:
        mark(rows, case, "unavailable", note)
    rows.extend(make_rows(args, [FALLBACK], workloads))
    save_csv(args.out / "results.csv", rows)
    await run_case(FALLBACK, rows, args, gpu, executable, flags, baseline_mode)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    parser.add_argument("--gpu", default="0", help="physical NVML index or GPU UUID")
    parser.add_argument("--requests", type=int, default=300, help="requests per workload per repeat")
    parser.add_argument("--rate", type=float, default=24, help="mean offered requests/sec")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--probe-trials", type=int, default=12, help="paired trials per repeat")
    parser.add_argument("--workloads", choices=(*WORKLOADS, *BURST_WORKLOADS), nargs="+", default=WORKLOADS)
    parser.add_argument("--chunked-budgets", nargs="+", type=int, default=[8192, 1024],
                        help="batched-token budgets to test with chunked prefill (default: 8192 1024)")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--gpu-utilization", type=float, default=.7)
    parser.add_argument("--startup-timeout", type=float, default=900)
    args = parser.parse_args()
    if args.requests < 10 or args.requests % 10:
        parser.error("--requests must be a positive multiple of ten")
    if not (math.isfinite(args.rate) and args.rate > 0 and args.repeats >= 1 and args.probe_trials >= 1):
        parser.error("--rate, --repeats and --probe-trials must be positive")
    if not (0 < args.gpu_utilization <= 1 and math.isfinite(args.startup_timeout) and args.startup_timeout > 0):
        parser.error("use 0 < --gpu-utilization <= 1 and a positive startup timeout")
    if any(name in BURST_WORKLOADS for name in args.workloads) and args.requests < 20:
        parser.error("Burst workloads require at least 20 requests")
    if len(set(args.workloads)) != len(args.workloads):
        parser.error("--workloads must not contain duplicates")
    if min(args.chunked_budgets) < BASELINE.seqs or len(set(args.chunked_budgets)) != len(args.chunked_budgets):
        parser.error(f"--chunked-budgets must contain unique integers of at least {BASELINE.seqs}")
    return args


def main():
    args = parse_args()
    chunked_cases = tuple(Case(f"chunked_{tokens}", True, tokens, BASELINE.seqs)
                          for tokens in args.chunked_budgets)
    rows = make_rows(args, (BASELINE, *chunked_cases), args.workloads)
    try:
        args.out.mkdir(parents=True, exist_ok=False)
    except OSError as error:
        sys.exit(str(error))
    save_csv(args.out / "results.csv", rows)
    nvml = None
    gpu_ready = False
    try:
        if sys.platform != "linux":
            raise RuntimeError("the GPU benchmark requires Linux with an NVIDIA CUDA GPU")
        executable = shutil.which("vllm")
        if not executable:
            raise RuntimeError("vLLM CLI is missing; install requirements-gpu.txt")
        import pynvml as nvml

        nvml.nvmlInit()
        gpu_ready = True
        gpu = GPU(nvml, args.gpu)
        help_result = subprocess.run([executable, "serve", "--help=all"],
                                     capture_output=True, text=True, timeout=120, env=gpu.vllm_env())
        if help_result.returncode:
            detail = help_result.stderr.strip() or help_result.stdout.strip()
            raise RuntimeError(f"vLLM CLI preflight exited with code {help_result.returncode}\n{detail[-3000:]}")
        flags = find_chunk_flags(help_result.stdout + help_result.stderr)
        metadata = {
            "args": {**vars(args), "out": str(args.out)},
            "gpu": {"index": gpu.index, "uuid": gpu.uuid, "name": gpu.name,
                    "total_mib": gpu.total_mib},
            "driver": nvml.nvmlSystemGetDriverVersion(), "vllm": version("vllm"),
            "model": MODEL, "model_revision": REVISION, "supported_chunk_flags": flags,
        }
        (args.out / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
        asyncio.run(experiment(args, rows, gpu, executable, flags, chunked_cases, args.workloads))
    except KeyboardInterrupt:
        sys.exit("Interrupted. Completed rows and traces remain in the output directory.")
    except (RuntimeError, OSError, ImportError, subprocess.SubprocessError, httpx.HTTPError) as error:
        sys.exit(f"Benchmark stopped: {error}")
    finally:
        if gpu_ready:
            nvml.nvmlShutdown()
        save_csv(args.out / "results.csv", rows)
    if any(row["status"] == "incomplete" for row in rows):
        sys.exit("Some runs were incomplete. See results.csv and the request traces.")


if __name__ == "__main__":
    main()
