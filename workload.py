"""Workload generation and streaming measurements for the vLLM completions API."""

import asyncio
from dataclasses import dataclass, field, replace
import json
import random
from time import perf_counter

import httpx


MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
SHORT = 128
LONG = 4096
OUTPUT = 64
PROBE_OUTPUT = 128
PROBE_GAPS = 32
SOURCE_TEXT = """The lab notebook records one experiment at a time. A server receives
requests from several clients. Some requests include lengthy documents, while others
contain only a short question. The scheduler assigns work to each batch. A batch can
include prompt processing and the generation of new tokens. The graphics processor
keeps model weights and attention state in memory. Each experiment records the time
of arrival, the first result, and the last result. Compare two runs at the same
arrival rate. Keep the model, hardware, and generated sequence length fixed.
If a measurement changes, check whether the queue grew or whether individual
requests took longer to make progress. Repeat the experiment to see how much of
the effect is visible across runs. Record the software version and settings."""


@dataclass(frozen=True)
class Request:
    index: int
    offset_s: float
    prompt: list[int]
    output_tokens: int = OUTPUT

    @property
    def kind(self):
        return "long" if len(self.prompt) == LONG else "short"


@dataclass
class Trace:
    request_id: int
    kind: str
    scheduled_s: float
    sent_s: float
    done_s: float | None = None
    token_events: list[tuple[float, int]] = field(default_factory=list)
    prompt_tokens: int = 0
    output_tokens: int = 0
    error: str = ""

    @property
    def gaps_ms(self):
        return [
            (right[0] - left[0]) * 1000
            for left, right in zip(self.token_events, self.token_events[1:])
        ]


def make_prompt(rng, pool, length):
    return rng.choices(pool, k=length)


def make_workloads(count, rate, seed, pool):
    """Replay the same schedule and short prompts; only swap one tenth for long ones."""
    if count < 10 or count % 10 or rate <= 0 or not pool:
        raise ValueError("Use a positive rate, a token pool, and a multiple of ten requests")
    arrivals = random.Random(seed)
    mix = random.Random(seed + 1)
    prompts = random.Random(seed + 2)
    long_prompts = random.Random(seed + 3)
    long_slots = set(mix.sample(range(count), count // 10))
    short_only, mixed = [], []
    offset = 0.0
    for index in range(count):
        short = Request(index, offset, make_prompt(prompts, pool, SHORT))
        short_only.append(short)
        mixed.append(
            Request(index, offset, make_prompt(long_prompts, pool, LONG))
            if index in long_slots
            else short
        )
        offset += arrivals.expovariate(rate)
    return {"short_only": short_only, "mixed": mixed}


BURST_WORKLOADS = ("long_spread", "long_burst")


def make_burst_workloads(mixed):
    """Move the same prompts through fixed arrival slots in blocks of 50 arrivals."""
    prompts = {kind: [r for r in mixed if r.kind == kind] for kind in ("short", "long")}
    if len(prompts["long"]) < 2 or len(prompts["long"]) * 10 != len(mixed):
        raise ValueError("Burst comparison requires at least 20 requests with a 90/10 mix")

    spread = {start + 5 for start in range(0, len(mixed), 10)}
    burst = set()
    for start in range(0, len(mixed), 50):
        size = min(50, len(mixed) - start)
        count = size // 10
        center = start + (size - count) // 2
        burst.update(range(center, center + count))

    result = {}
    for name, long_slots in zip(BURST_WORKLOADS, (spread, burst), strict=True):
        short_prompts, long_prompts = iter(prompts["short"]), iter(prompts["long"])
        result[name] = [
            replace(next(long_prompts if index in long_slots else short_prompts),
                    index=slot.index, offset_s=slot.offset_s)
            for index, slot in enumerate(mixed)
        ]
    return result


async def token_pool(client):
    response = await client.post(
        "/tokenize", json={"model": MODEL, "prompt": SOURCE_TEXT, "add_special_tokens": False}
    )
    response.raise_for_status()
    pool = list(dict.fromkeys(response.json()["tokens"]))
    if not pool:
        raise RuntimeError("The serving tokenizer returned no prompt tokens")
    return pool


async def stream(client, request, scheduled_s, on_first_token=None):
    body = {
        "model": MODEL,
        "prompt": request.prompt,
        "add_special_tokens": False,
        "temperature": 0,
        "ignore_eos": True,
        "max_tokens": request.output_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "return_token_ids": True,
    }
    trace = Trace(request.index, request.kind, scheduled_s, perf_counter())
    done = False
    try:
        async with asyncio.timeout(120), client.stream("POST", "/v1/completions", json=body) as response:
            if response.is_error:
                detail = (await response.aread()).decode(errors="replace")
                raise ValueError(f"HTTP {response.status_code}: {detail[:500]}")
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                now = perf_counter()
                payload = line.removeprefix("data:").strip()
                if payload == "[DONE]":
                    done = True
                    trace.done_s = now
                    break
                event = json.loads(payload)
                if "error" in event:
                    raise ValueError(str(event["error"]))
                for choice in event.get("choices", []):
                    ids = choice.get("token_ids")
                    if ids:
                        trace.token_events.append((now, len(ids)))
                        if len(trace.token_events) == 1 and on_first_token is not None:
                            on_first_token()
                if usage := event.get("usage"):
                    trace.prompt_tokens = usage["prompt_tokens"]
                    trace.output_tokens = usage["completion_tokens"]
        if not done:
            raise ValueError("stream ended before [DONE]")
        if trace.prompt_tokens != len(request.prompt):
            raise ValueError(f"expected {len(request.prompt)} prompt tokens, got {trace.prompt_tokens}")
        received = sum(count for _, count in trace.token_events)
        if received != trace.output_tokens or received != request.output_tokens:
            raise ValueError(f"expected {request.output_tokens} output tokens, got {received} IDs "
                             f"and {trace.output_tokens} in server usage")
    except (httpx.HTTPError, TimeoutError, ValueError, KeyError, TypeError) as error:
        trace.error = f"{type(error).__name__}: {error}"
        trace.done_s = perf_counter()
    return trace


async def replay(client, requests):
    """Launch arrivals against a monotonic clock, independent of completions."""
    start = perf_counter()

    async def send(request):
        scheduled = start + request.offset_s
        await asyncio.sleep(max(0, scheduled - perf_counter()))
        return await stream(client, request, scheduled)

    return start, await asyncio.gather(*(send(request) for request in requests))


def probe_metrics(control, treatment, neighbor):
    """Measure paired early decode gaps and verify client-observed overlap."""
    if any(trace.error for trace in (control, treatment, neighbor)):
        return {"status": "incomplete", "reason": "a probe stream failed"}
    if min(len(control.gaps_ms), len(treatment.gaps_ms)) < PROBE_GAPS:
        return {"status": "incomplete", "reason": "too few token-bearing events"}
    first_long_token = neighbor.token_events[0][0]
    early_events = treatment.token_events[:PROBE_GAPS + 1]
    overlap = [
        gap for gap, (left, _), (right, _) in
        zip(treatment.gaps_ms, early_events, early_events[1:])
        if max(left, neighbor.sent_s) < min(right, first_long_token)
    ]
    return {
        "status": "measured" if overlap else "no overlap",
        "reason": "" if overlap else "long TTFT window missed the early short decode window",
        "control_max_gap_ms": max(control.gaps_ms[:PROBE_GAPS]),
        "treatment_max_gap_ms": max(treatment.gaps_ms[:PROBE_GAPS]),
        "overlap_max_gap_ms": max(overlap) if overlap else None,
    }


async def probe(client, seed, trials, pool):
    """In each pair, replay one short prompt alone and alongside a long prefill."""
    rng = random.Random(seed)
    orders = [index % 2 == 0 for index in range(trials)]
    rng.shuffle(orders)
    records = []
    for index, treatment_first in enumerate(orders):
        short = Request(index, 0, make_prompt(rng, pool, SHORT), PROBE_OUTPUT)
        long = Request(index, 0, make_prompt(rng, pool, LONG))
        neighbor_task = None

        def start_neighbor():
            nonlocal neighbor_task
            neighbor_task = asyncio.create_task(stream(client, long, perf_counter()))

        for with_neighbor in (treatment_first, not treatment_first):
            if with_neighbor:
                treatment = await stream(client, short, perf_counter(), start_neighbor)
                neighbor = await neighbor_task if neighbor_task else None
            else:
                control = await stream(client, short, perf_counter())
        metrics = (
            probe_metrics(control, treatment, neighbor) if neighbor
            else {"status": "incomplete", "reason": "short stream never triggered neighbor"}
        )
        records.append({
            "trial": index + 1, "treatment_first": treatment_first,
            "control": control, "treatment": treatment, "neighbor": neighbor, **metrics,
        })
    return records
