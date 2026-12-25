"""
LLMOps Metrics Aggregator (Day 19 — Track B).

Computes rolling P50 / P95 / P99 latency, error rate, throughput, token/cost
totals, per-tool/branch success rates, and Day 16 `parse_mode` breakdown from
JSONL trace spans.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Optional


def percentile(values: list[float], pct: float) -> float:
    """
    Compute linear-interpolated percentile (`0 <= pct <= 100`) on `values`.
    Returns `0.0` when `values` is empty.
    """
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return round(ordered[0], 3)
    p = max(0.0, min(100.0, float(pct)))
    pos = (p / 100.0) * (len(ordered) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    val = ordered[lo] + frac * (ordered[hi] - ordered[lo])
    return round(val, 3)


def compute_llmops_metrics(
    events: list[dict[str, Any]],
    *,
    window_seconds: Optional[float] = None,
) -> dict[str, Any]:
    """
    Aggregate span telemetry into request-level and tool-level LLMOps metrics.
    """
    filtered = list(events or [])
    if window_seconds is not None and filtered:
        max_ts = max(float(e.get("timestamp_ms", 0.0)) for e in filtered)
        cutoff = max_ts - (float(window_seconds) * 1000.0)
        filtered = [e for e in filtered if float(e.get("timestamp_ms", 0.0)) >= cutoff]

    if not filtered:
        return {
            "total_spans": 0,
            "total_requests": 0,
            "latency_ms": {
                "p50": 0.0,
                "p95": 0.0,
                "p99": 0.0,
                "min": 0.0,
                "max": 0.0,
                "mean": 0.0,
            },
            "error_rate": 0.0,
            "throughput_rps": 0.0,
            "tokens": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
            "cost": {"total_estimated_cost_usd": 0.0, "avg_cost_per_request_usd": 0.0},
            "tool_success_rates": {},
            "parse_mode_breakdown": {
                "llm_structured": 0,
                "repaired_json": 0,
                "deterministic_fallback": 0,
                "short_circuit_degraded": 0,
            },
            "error_counts_by_type": {},
        }

    # Group spans per request_id for request-level latency & error calculations
    by_req: dict[str, list[dict[str, Any]]] = defaultdict(list)
    tool_stats: dict[str, dict[str, int]] = defaultdict(
        lambda: {"total": 0, "ok": 0, "failed": 0, "pending_approval": 0}
    )
    parse_modes: Counter[str] = Counter()
    error_types: Counter[str] = Counter()

    total_in_tokens = 0
    total_out_tokens = 0
    total_cost_usd = 0.0
    timestamps: list[float] = []

    for ev in filtered:
        req_id = str(ev.get("request_id") or ev.get("trace_id") or "unknown")
        by_req[req_id].append(ev)
        if ev.get("timestamp_ms") is not None:
            timestamps.append(float(ev["timestamp_ms"]))

        total_in_tokens += int(ev.get("input_tokens") or 0)
        total_out_tokens += int(ev.get("output_tokens") or 0)
        total_cost_usd += float(ev.get("estimated_cost_usd") or 0.0)

        span_name = str(ev.get("span_name") or "unknown")
        status = str(ev.get("tool_status") or "ok")
        if span_name != "request":
            tool_stats[span_name]["total"] += 1
            if status in ("ok", "partial"):
                tool_stats[span_name]["ok"] += 1
            elif status == "pending_approval":
                tool_stats[span_name]["pending_approval"] += 1
            elif status == "failed":
                tool_stats[span_name]["failed"] += 1

        pm = ev.get("parse_mode")
        if pm:
            parse_modes[str(pm)] += 1

        err_t = ev.get("error_type")
        if err_t:
            error_types[str(err_t)] += 1

    request_latencies: list[float] = []
    failed_requests = 0
    for req_spans in by_req.values():
        root_spans = [s for s in req_spans if s.get("span_name") == "request"]
        if root_spans:
            lat = max(float(s.get("duration_ms") or 0.0) for s in root_spans)
        else:
            lat = max(float(s.get("duration_ms") or 0.0) for s in req_spans)
        request_latencies.append(lat)

        if any(
            s.get("tool_status") == "failed" or bool(s.get("error_type"))
            for s in req_spans
        ):
            failed_requests += 1

    total_reqs = len(by_req)
    mean_lat = round(sum(request_latencies) / total_reqs, 3) if total_reqs else 0.0
    error_rate = round(failed_requests / total_reqs, 4) if total_reqs else 0.0

    # Compute throughput over observed time window (minimum 1ms floor for same-ms bursts)
    if len(timestamps) >= 2:
        span_sec = max((max(timestamps) - min(timestamps)) / 1000.0, 0.001)
        throughput_rps = round(total_reqs / span_sec, 3)
    else:
        total_sec = max(sum(request_latencies) / 1000.0, 0.001)
        throughput_rps = round(total_reqs / total_sec, 3)

    tool_success_summary: dict[str, dict[str, Any]] = {}
    for name, counts in sorted(tool_stats.items()):
        total_calls = counts["total"]
        non_failed = counts["ok"] + counts["pending_approval"]
        tool_success_summary[name] = {
            **counts,
            "success_rate": (
                round(non_failed / total_calls, 4) if total_calls else 0.0
            ),
        }

    parse_mode_summary = {
        "llm_structured": int(parse_modes.get("llm_structured", 0)),
        "repaired_json": int(parse_modes.get("repaired_json", 0)),
        "deterministic_fallback": int(parse_modes.get("deterministic_fallback", 0)),
        "short_circuit_degraded": int(parse_modes.get("short_circuit_degraded", 0)),
    }

    return {
        "total_spans": len(filtered),
        "total_requests": total_reqs,
        "latency_ms": {
            "p50": percentile(request_latencies, 50),
            "p95": percentile(request_latencies, 95),
            "p99": percentile(request_latencies, 99),
            "min": round(min(request_latencies), 3),
            "max": round(max(request_latencies), 3),
            "mean": mean_lat,
        },
        "error_rate": error_rate,
        "throughput_rps": throughput_rps,
        "tokens": {
            "input_tokens": total_in_tokens,
            "output_tokens": total_out_tokens,
            "total_tokens": total_in_tokens + total_out_tokens,
        },
        "cost": {
            "total_estimated_cost_usd": round(total_cost_usd, 8),
            "avg_cost_per_request_usd": (
                round(total_cost_usd / total_reqs, 8) if total_reqs else 0.0
            ),
        },
        "tool_success_rates": tool_success_summary,
        "parse_mode_breakdown": parse_mode_summary,
        "error_counts_by_type": dict(error_types),
    }
