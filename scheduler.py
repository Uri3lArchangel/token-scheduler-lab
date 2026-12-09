"""Deterministic, CPU-only simulation of iteration-level LLM request scheduling."""
from __future__ import annotations

import argparse
from collections import Counter, deque
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import random
import sys

MAX_REQUESTS = 100_000
MAX_TOKENS = 1_000_000


@dataclass(frozen=True)
class Request:
    id: str
    arrival_ms: int
    prompt_tokens: int
    output_tokens: int

    @property
    def reservation(self):
        return self.prompt_tokens + self.output_tokens


@dataclass(frozen=True)
class Config:
    batch_tokens: int = 128
    active_limit: int = 12
    kv_tokens: int = 6144
    queue_limit: int = 64
    chunk_tokens: int = 32
    lookahead: int = 8
    max_bypass: int = 3

    def validate(self):
        for field_name, value in vars(self).items():
            lo = 0 if field_name == "max_bypass" else 1
            if type(value) is not int or not lo <= value <= MAX_TOKENS:
                raise ValueError(f"{field_name} must be an integer in [{lo}, {MAX_TOKENS}]")


@dataclass
class State:
    request: Request
    prefill: int
    decode: int
    bypasses: int = 0
    admitted_ms: int | None = None
    first_ms: int | None = None
    finish_ms: int | None = None
    reject_reason: str | None = None


@dataclass
class Simulation:
    results: list[State]
    horizon_ms: int
    steps: int
    peaks: dict[str, int]
    work: Counter = field(default_factory=Counter)


def validate_trace(requests):
    if not requests or len(requests) > MAX_REQUESTS:
        raise ValueError(f"trace must contain 1 through {MAX_REQUESTS} requests")
    seen = set()
    for r in requests:
        if not isinstance(r.id, str) or not r.id or len(r.id) > 128 or r.id in seen:
            raise ValueError(f"invalid or repeated request id: {r.id!r}")
        seen.add(r.id)
        for name, lo, hi in (
            ("arrival_ms", 0, 10**9),
            ("prompt_tokens", 1, MAX_TOKENS),
            ("output_tokens", 1, MAX_TOKENS),
        ):
            value = getattr(r, name)
            if type(value) is not int or not lo <= value <= hi:
                raise ValueError(f"{r.id}: {name} must be an integer in [{lo}, {hi}]")


def strict_object(pairs):
    row = {}
    for key, value in pairs:
        if key in row:
            raise ValueError(f"duplicate field: {key}")
        row[key] = value
    return row


def from_jsonl(path):
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            try:
                row = json.loads(line, object_pairs_hook=strict_object)
                if not isinstance(row, dict) or set(row) != {
                    "id", "arrival_ms", "prompt_tokens", "output_tokens"
                }:
                    raise ValueError("expected id, arrival_ms, prompt_tokens, output_tokens")
                rows.append(Request(**row))
                if len(rows) > MAX_REQUESTS:
                    raise ValueError("trace exceeds maximum request count")
            except (TypeError, ValueError) as error:
                raise ValueError(f"{path.name}:{number}: {error}") from error
    return rows


def workload(seed, count, profile):
    rand = random.Random(seed)
    time = 0
    result = []
    for i in range(count):
        if profile == "burst":
            time += 48 if i and i % 24 == 0 else 0
        else:
            time += rand.randint(22, 50)
        # A repeating large-prompt cohort plus mixed short/long generations.
        prompt = rand.randint(480, 1000) if i % 7 == 0 else rand.randint(12, 190)
        output = rand.randint(6, 30) if i % 5 else rand.randint(36, 85)
        result.append(Request(f"r{i:05}", time, prompt, output))
    return result


def advance(ready, budget, step):
    """Round robin decode with a persistent queue across iterations."""
    for _ in range(min(len(ready), budget)):
        s = ready.popleft()
        s.decode -= 1
        step.append(s)
        if s.decode:
            ready.append(s)


def simulate(requests, cfg, policy):
    cfg.validate()
    validate_trace(requests)
    if policy not in {"fifo", "decode-first"}:
        raise ValueError("unsupported policy")
    # Python sort is stable: input order breaks same-timestamp ties.
    incoming = deque(State(r, r.prompt_tokens, r.output_tokens)
                     for r in sorted(requests, key=lambda x: x.arrival_ms))
    results = list(incoming)
    waiting = deque()
    prefill = deque()
    decode = deque()
    reserved = active = now = steps = 0
    peaks = dict(queue=0, active=0, kv_tokens=0, batch_tokens=0)
    work = Counter(prefill_tokens=0, decode_tokens=0, max_bypasses=0)
    origin = incoming[0].request.arrival_ms

    while incoming or waiting or active:
        if not waiting and not active:
            now = max(now, incoming[0].request.arrival_ms)
        while incoming and incoming[0].request.arrival_ms <= now:
            s = incoming.popleft()
            if s.request.reservation > cfg.kv_tokens:
                s.reject_reason = "request_exceeds_kv_budget"
            elif len(waiting) >= cfg.queue_limit:
                s.reject_reason = "queue_full"
            else:
                waiting.append(s)
                peaks["queue"] = max(peaks["queue"], len(waiting))

        while waiting and active < cfg.active_limit:
            free = cfg.kv_tokens - reserved
            candidates = min(len(waiting), cfg.lookahead if policy == "decode-first" else 1)
            selected = None
            for i in range(candidates):
                s = waiting[i]
                if s.request.reservation <= free:
                    selected = i
                    break
                if s.bypasses >= cfg.max_bypass:
                    break
            if selected is None:
                break
            for i in range(selected):
                waiting[i].bypasses += 1
                work["max_bypasses"] = max(work["max_bypasses"], waiting[i].bypasses)
            s = waiting[selected]
            del waiting[selected]
            s.admitted_ms = now
            prefill.append(s)
            active += 1
            reserved += s.request.reservation
            peaks["active"] = max(peaks["active"], active)
            peaks["kv_tokens"] = max(peaks["kv_tokens"], reserved)

        if not active:
            # All observed requests may have been rejected as oversized.
            if waiting:
                raise RuntimeError("scheduler failed to admit a feasible request")
            continue

        remaining = cfg.batch_tokens
        decoded = []
        newly_ready = []
        if policy == "decode-first":
            advance(decode, remaining, decoded)
            remaining -= len(decoded)
        # FIFO spends its budget on the head prefill first. The alternative
        # gives each eligible request at most a chunk per iteration.
        prefill_turns = len(prefill)
        prefilled = 0
        for _ in range(prefill_turns):
            if not prefill or remaining == 0:
                break
            s = prefill.popleft()
            take = min(s.prefill, remaining,
                       cfg.chunk_tokens if policy == "decode-first" else remaining)
            s.prefill -= take
            prefilled += take
            remaining -= take
            if s.prefill == 0:
                newly_ready.append(s)
            elif policy == "decode-first":
                prefill.append(s)
            else:
                prefill.appendleft(s)
        if policy == "fifo":
            advance(decode, remaining, decoded)

        used = prefilled + len(decoded)
        if not 0 < used <= cfg.batch_tokens:
            raise RuntimeError("invalid batch token accounting")
        peaks["batch_tokens"] = max(peaks["batch_tokens"], used)
        # 1ms dispatch cost plus independently rounded synthetic token costs.
        now += 1 + (prefilled + 31) // 32 + (len(decoded) + 7) // 8
        steps += 1
        work["prefill_tokens"] += prefilled
        work["decode_tokens"] += len(decoded)
        decode.extend(newly_ready)
        for s in decoded:
            if s.first_ms is None:
                s.first_ms = now
            if s.decode == 0:
                s.finish_ms = now
                active -= 1
                reserved -= s.request.reservation

    if active != 0 or reserved != 0:
        raise RuntimeError("active reservation leaked")
    return Simulation(results, now - origin, steps, peaks, work)


def quantile(vals, fraction):
    return sorted(vals)[math.ceil(len(vals) * fraction) - 1] if vals else None


def summary(sim, ttft_slo_ms=None, end_to_end_slo_ms=None):
    done = [s for s in sim.results if s.finish_ms is not None]
    rejects = Counter(s.reject_reason for s in sim.results if s.reject_reason)
    ttft = [s.first_ms - s.request.arrival_ms for s in done]
    latency = [s.finish_ms - s.request.arrival_ms for s in done]
    report = {
        "completed": len(done),
        "rejected": sum(rejects.values()),
        "rejection_reasons": dict(sorted(rejects.items())),
        "time_to_first_token_ms": {"p50": quantile(ttft, .5), "p95": quantile(ttft, .95)},
        "end_to_end_ms": {"p50": quantile(latency, .5), "p95": quantile(latency, .95)},
        "horizon_ms": sim.horizon_ms,
        "iterations": sim.steps,
        "completions_per_sim_second": round(1000 * len(done) / sim.horizon_ms, 3)
        if sim.horizon_ms else 0.0,
        "output_tokens_per_sim_second": round(1000 * sim.work["decode_tokens"] / sim.horizon_ms, 3)
        if sim.horizon_ms else 0.0,
        "peaks": sim.peaks,
        "work": dict(sim.work),
    }

    if ttft_slo_ms is not None or end_to_end_slo_ms is not None:
        met = sum(
            (ttft_slo_ms is None or first <= ttft_slo_ms)
            and (end_to_end_slo_ms is None or end <= end_to_end_slo_ms)
            for first, end in zip(ttft, latency, strict=True)
        )
        report["slo"] = {
            "met": met,
            "completed_but_missed": len(done) - met,
            "fraction_of_all_requests": round(met / len(sim.results), 6),
            "goodput_requests_per_sim_second": round(1000 * met / sim.horizon_ms, 3)
            if sim.horizon_ms else 0.0,
        }
    return report


def compare(requests, config, detail=False, *, ttft_slo_ms=None, end_to_end_slo_ms=None):
    for name, budget in (("ttft_slo_ms", ttft_slo_ms),
                         ("end_to_end_slo_ms", end_to_end_slo_ms)):
        if budget is not None and (type(budget) is not int or budget < 1):
            raise ValueError(f"{name} must be a positive integer")

    a, b = (simulate(requests, config, p) for p in ("fifo", "decode-first"))
    common = [
        (x, y) for x, y in zip(a.results, b.results, strict=True)
        if x.finish_ms is not None and y.finish_ms is not None
    ]
    output = {
        "model": "synthetic-discrete-event-v1",
        "requests": len(a.results),
        "config": vars(config),
        "fifo": summary(a, ttft_slo_ms, end_to_end_slo_ms),
        "decode_first": summary(b, ttft_slo_ms, end_to_end_slo_ms),
        "paired": {
            "completed_by_both": len(common),
            "ttft_delta_decode_first_minus_fifo_ms_p50": quantile(
                [y.first_ms - x.first_ms for x, y in common], .5
            ),
            "end_to_end_delta_decode_first_minus_fifo_ms_p50": quantile(
                [y.finish_ms - x.finish_ms for x, y in common], .5
            ),
        },
    }
    if ttft_slo_ms is not None or end_to_end_slo_ms is not None:
        output["slo_thresholds_ms"] = {"time_to_first_token": ttft_slo_ms,
                                       "end_to_end": end_to_end_slo_ms}
    if detail:
        output["per_request"] = [
            {
                **vars(x.request),
                "fifo": outcome(x),
                "decode_first": outcome(y),
            }
            for x, y in zip(a.results, b.results, strict=True)
        ]
    return output


def outcome(s):
    return {
        "admitted_ms": s.admitted_ms,
        "first_token_ms": s.first_ms,
        "finished_ms": s.finish_ms,
        "reject_reason": s.reject_reason,
        "bypasses": s.bypasses,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, help="read requests as newline-delimited JSON")
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--count", type=int, default=240)
    parser.add_argument("--profile", choices=["steady", "burst"], default="burst")
    parser.add_argument("--detail", action="store_true", help="include individual request outcomes")
    parser.add_argument("--ttft-slo-ms", type=int, help="maximum time to first token (inclusive)")
    parser.add_argument("--end-to-end-slo-ms", type=int, help="maximum end-to-end latency (inclusive)")
    for name, default in vars(Config()).items():
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=default)
    args = parser.parse_args(argv)
    if not 1 <= args.count <= MAX_REQUESTS:
        parser.error(f"--count must be between 1 and {MAX_REQUESTS}")
    try:
        config = Config(**{name: getattr(args, name) for name in vars(Config())})
        rows = from_jsonl(args.trace) if args.trace else workload(args.seed, args.count, args.profile)
        report = compare(rows, config, args.detail, ttft_slo_ms=args.ttft_slo_ms,
                         end_to_end_slo_ms=args.end_to_end_slo_ms)
        report["input"] = (
            {"kind": "jsonl"}
            if args.trace
            else {"kind": "seeded", "profile": args.profile, "seed": args.seed}
        )
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    except (ValueError, OSError, UnicodeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
