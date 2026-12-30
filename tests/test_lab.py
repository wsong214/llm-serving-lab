import asyncio
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from benchmark import (
    BASELINE, CHUNKED, FALLBACK, GPU, bulk_metrics, effective_settings, experiment, find_chunk_flags,
    make_rows, quantile, save_csv, summarize_probe,
)
from plot_results import make_plots, paired_changes
from workload import LONG, OUTPUT, PROBE_GAPS, SHORT, Request, Trace, make_workloads, probe_metrics, stream


@pytest.mark.parametrize("device", ["2", "GPU-test"])
def test_vllm_receives_numeric_nvml_index_for_either_gpu_selector(monkeypatch, device):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-parent")
    monkeypatch.setenv("MPLBACKEND", "module://matplotlib_inline.backend_inline")
    handle = object()
    nvml = SimpleNamespace(
        nvmlDeviceGetHandleByIndex={2: handle}.__getitem__,
        nvmlDeviceGetHandleByUUID={"GPU-test": handle}.__getitem__,
        nvmlDeviceGetIndex={handle: 2}.__getitem__,
        nvmlDeviceGetUUID={handle: "GPU-test"}.__getitem__,
        nvmlDeviceGetName={handle: "Test GPU"}.__getitem__,
        nvmlDeviceGetMemoryInfo={handle: SimpleNamespace(total=1024 * 2**20)}.__getitem__,
    )
    gpu = GPU(nvml, device)

    env = gpu.vllm_env()

    assert int(env["CUDA_VISIBLE_DEVICES"]) == gpu.index == 2
    assert env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    assert env["MPLBACKEND"] == "Agg"
    assert gpu.handle is handle and gpu.uuid == "GPU-test"


def test_workloads_are_matched_and_exact():
    workloads = make_workloads(100, 20, 42, range(100, 500))
    assert workloads == make_workloads(100, 20, 42, range(100, 500))
    assert workloads != make_workloads(100, 20, 43, range(100, 500))
    control, mixed = workloads.values()
    assert [len(r.prompt) for r in control] == [SHORT] * 100
    assert sum(len(r.prompt) == LONG for r in mixed) == 10
    assert all(len(r.prompt) in (SHORT, LONG) and r.output_tokens == OUTPUT for r in mixed)
    assert all(a.index == b.index and a.offset_s == b.offset_s for a, b in zip(control, mixed))
    assert all(a.prompt == b.prompt for a, b in zip(control, mixed) if b.kind == "short")
    offsets = [r.offset_s for r in control]
    assert offsets[0] == 0 and offsets == sorted(set(offsets))


@pytest.mark.parametrize("fault", ["", "missing done", "bad usage", "http error"])
def test_stream_uses_ids_and_checks_complete_usage(fault):
    seen = []

    async def handler(req):
        body = json.loads(req.content)
        assert req.url.path == "/v1/completions"
        assert len(body["prompt"]) == SHORT and body["ignore_eos"] and body["return_token_ids"]
        if fault == "http error":
            return httpx.Response(422, text="invalid prompt")
        events = [
            {"choices": [{"text": "metadata", "token_ids": []}]},
            {"choices": [{"text": "", "token_ids": [1, 2]}]},
            {"choices": [{"text": "x", "token_ids": [3]}]},
            {"choices": [], "usage": {"prompt_tokens": SHORT, "completion_tokens": 4 if fault else 3}},
        ]
        body = "".join("data: " + json.dumps(event) + "\n\n" for event in events)
        if fault != "missing done":
            body += "data: [DONE]\n\n"
        return httpx.Response(200, text=body)

    async def run():
        async with httpx.AsyncClient(base_url="http://test", transport=httpx.MockTransport(handler)) as client:
            return await stream(client, Request(0, 0, [2] * SHORT, 3), 0, lambda: seen.append(True))

    trace = asyncio.run(run())
    if fault:
        assert trace.error
    else:
        assert trace.error == ""
        assert trace.output_tokens == 3
        assert [count for _, count in trace.token_events] == [2, 1]
        assert trace.sent_s <= trace.token_events[0][0] <= trace.done_s
    assert seen == ([] if fault == "http error" else [True])


def test_bulk_metrics_hold_back_incomplete_run_and_calculate_rates():
    short = Trace(1, "short", 9, 9, 10, [(9.2, 32), (9.4, 32)], SHORT, OUTPUT)
    long = Trace(2, "long", 9, 9, 11, [(10.1, 64)], LONG, OUTPUT)
    row = bulk_metrics(9, [short, long], [500, 504, 503], 2)
    assert row["short_ttft_p99_ms"] == pytest.approx(200)
    assert row["long_e2e_p50_ms"] == 2000
    assert row["output_tok_s"] == 64
    assert row["total_tok_s"] == 2176
    assert row["gpu_peak_mib"] == 504
    assert row["status"] == "measured"
    long.error = "truncated"
    failed = bulk_metrics(9, [short, long], [500], 2)
    assert failed["status"] == "incomplete" and failed["errors"] == 1
    assert "short_ttft_p99_ms" not in failed and "output_tok_s" not in failed
    assert quantile([1, 2, 3], .95) == pytest.approx(2.9)


def test_probe_uses_early_decode_gap_and_checks_overlap():
    control = Trace(1, "short", 10, 10, token_events=[(10 + i * .01, 1) for i in range(80)])
    treatment = Trace(
        1, "short", 10, 10,
        token_events=[(t + (.1 if i >= 3 else 0), 1) for i, (t, _) in enumerate(control.token_events)],
    )
    neighbor = Trace(1, "long", 10, 10.025, token_events=[(10.1, 1)])
    yes = probe_metrics(control, treatment, neighbor)
    assert yes["status"] == "measured"
    assert yes["overlap_max_gap_ms"] == pytest.approx(110)
    assert summarize_probe([yes])["probe_paired_delta_p50_ms"] == pytest.approx(100)
    neighbor.sent_s = 11
    neighbor.token_events = [(11.1, 1)]
    no = probe_metrics(control, treatment, neighbor)
    assert no["status"] == "no overlap"
    assert summarize_probe([no])["status"] == "no overlap"
    treatment.token_events = treatment.token_events[:PROBE_GAPS]
    assert probe_metrics(control, treatment, neighbor)["status"] == "incomplete"


@pytest.mark.parametrize("mode", ["supported", "no flags", "forced on", "rejected off", "forced off"])
def test_matrix_falls_back_only_when_toggle_is_unavailable(tmp_path, monkeypatch, mode):
    flags = find_chunk_flags("--enable-chunked-prefill | --no-enable-chunked-prefill")
    assert find_chunk_flags("--enable-chunked-prefill") == {}
    if mode == "no flags":
        flags = {}
    args = SimpleNamespace(seed=12, repeats=1, rate=10, out=tmp_path)
    rows = make_rows(args, (BASELINE, *CHUNKED))
    visited = []

    async def fake_run(case, rows, args, gpu, executable, flags, baseline_mode=None):
        visited.append((case, baseline_mode))
        if case == BASELINE:
            if mode == "rejected off" and flags:
                return None
            return mode == "forced on"
        if case in CHUNKED and mode == "forced off":
            return None
        return case.chunked

    monkeypatch.setattr("benchmark.run_case", fake_run)
    asyncio.run(experiment(args, rows, None, "unused", flags))
    if mode == "supported":
        assert [case for case, _ in visited] == [BASELINE, *CHUNKED]
    else:
        assert visited[-1] == (FALLBACK, mode == "forced on")
        assert {r["status"] for r in rows if r["case"] == CHUNKED[1].name} == {"unavailable"}


def test_server_config_verifies_effective_scheduler():
    async def run(stream_interval):
        config = {"scheduler_config": {
            "max_num_batched_tokens": 8192, "max_num_seqs": 32, "stream_interval": stream_interval,
            "enable_chunked_prefill": False,
        }, "cache_config": {"enable_prefix_caching": False}}
        transport = httpx.MockTransport(lambda _: httpx.Response(200, json={"vllm_config": config}))
        async with httpx.AsyncClient(base_url="http://test", transport=transport) as client:
            return await effective_settings(client, BASELINE)

    assert asyncio.run(run(1))["scheduler_config"]["enable_chunked_prefill"] is False
    with pytest.raises(RuntimeError, match="stream_interval"):
        asyncio.run(run(2))


def test_custom_budget_runs_only_the_selected_workload(tmp_path, monkeypatch):
    from benchmark import Case

    budgets = (Case("chunked_4096", True, 4096, 32), Case("chunked_2048", True, 2048, 32))
    args = SimpleNamespace(seed=12, repeats=3, rate=12, out=tmp_path)
    workloads = ("mixed",)
    rows = make_rows(args, (BASELINE, *budgets), workloads)
    visited = []

    async def fake_run(case, rows, args, gpu, executable, flags):
        visited.append(case)
        assert [row["workload"] for row in rows if row["case"] == case.name] == ["mixed"] * 3
        return case.chunked

    monkeypatch.setattr("benchmark.run_case", fake_run)
    flags = find_chunk_flags("--enable-chunked-prefill --no-enable-chunked-prefill")
    asyncio.run(experiment(args, rows, None, "unused", flags, budgets, workloads))
    assert visited == [BASELINE, *budgets]


def test_plots_and_changes_use_only_measured_matched_repeats(tmp_path):
    args = SimpleNamespace(seed=10, repeats=2, rate=10)
    rows = make_rows(args, (BASELINE, *CHUNKED))
    rows[0].update(status="measured", short_ttft_p99_ms=10)
    rows[1].update(status="measured", short_ttft_p99_ms=20, output_tok_s=100)
    rows[7].update(status="measured", short_ttft_p99_ms=15, output_tok_s=90)
    rows[10].update(status="incomplete", short_ttft_p99_ms=200)
    csv_path = tmp_path / "results.csv"
    save_csv(csv_path, rows)
    with csv_path.open(newline="") as handle:
        data = list(csv.DictReader(handle))
    changes = "\n".join(paired_changes(data))
    assert "+100.0%" in changes and "-25.0%" in changes and "-10.0%" in changes
    make_plots(data, tmp_path)
    for name in ("tail_latency.png", "decode_throughput.png"):
        assert (Path(tmp_path) / name).read_bytes().startswith(b"\x89PNG")


def test_replay_dispatches_second_request_while_first_is_pending():
    from workload import replay

    async def run():
        second_sent = asyncio.Event()

        async def handler(req):
            prompt = json.loads(req.content)["prompt"]
            if prompt[0] == 1:
                await second_sent.wait()
            else:
                second_sent.set()
            events = [
                {"choices": [{"token_ids": [10]}]},
                {"usage": {"prompt_tokens": SHORT, "completion_tokens": 1}},
            ]
            body = "".join("data: " + json.dumps(event) + "\n\n" for event in events)
            return httpx.Response(200, text=body + "data: [DONE]\n\n")

        async with httpx.AsyncClient(base_url="http://test", transport=httpx.MockTransport(handler)) as client:
            requests = [Request(0, 0, [1] * SHORT, 1), Request(1, .01, [2] * SHORT, 1)]
            return await asyncio.wait_for(replay(client, requests), timeout=5)

    start, (first, second) = asyncio.run(run())
    assert not first.error and not second.error
    assert start <= first.sent_s < second.sent_s < first.done_s
    assert second.scheduled_s == start + .01


def test_burst_workloads_preserve_prompts_and_arrivals():
    from collections import Counter
    from workload import make_burst_workloads

    mixed = make_workloads(70, 12, 2026, range(100, 500))["mixed"]
    spread, burst = make_burst_workloads(mixed).values()
    for variant in (spread, burst):
        assert [(r.index, r.offset_s) for r in variant] == [(r.index, r.offset_s) for r in mixed]
        assert Counter((tuple(r.prompt), r.output_tokens) for r in variant) == Counter(
            (tuple(r.prompt), r.output_tokens) for r in mixed
        )
    assert [r.index for r in spread if r.kind == "long"] == [5, 15, 25, 35, 45, 55, 65]
    assert [r.index for r in burst if r.kind == "long"] == [22, 23, 24, 25, 26, 59, 60]


def test_goodput_requires_both_targets_and_shares_run_duration():
    from goodput_analysis import goodput_rows

    traces = []
    for index, (kind, first, gap) in enumerate((
        ("short", 0.2, 0.01), ("short", 0.2, 0.05), ("long", 1.6, 0.01), ("long", 2.1, 0.01),
    )):
        events = [(first + i * gap, 1) for i in range(OUTPUT)]
        traces.append(Trace(index, kind, 0, 0, 4, events, SHORT if kind == "short" else LONG, OUTPUT))
    rows = {r["request_class"]: r for r in goodput_rows(traces) if r["profile"] == "interactive"}
    assert set(rows) == {"short", "long"}
    for row in rows.values():
        assert row["passing"] == 1
        assert row["attainment"] == 0.5
        assert row["goodput_req_s"] == 0.25
