"""The measurement tools on synthetic data shaped like SGLang's /metrics and the course trace schema."""

import datetime as dt
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

import compare_bench  # noqa: E402
import plot_run  # noqa: E402
import summarize_run  # noqa: E402
import trace_stats  # noqa: E402
from scrape_metrics import parse_prometheus  # noqa: E402

METRICS = """# HELP sglang:num_running_reqs The number of running requests.
# TYPE sglang:num_running_reqs gauge
sglang:num_running_reqs{model_name="qwen3.6-35b-a3b-fp4",engine_type="unified",tp_rank="0"} 7.0
sglang:num_queue_reqs{model_name="qwen3.6-35b-a3b-fp4"} 2.0
sglang:token_usage{model_name="qwen3.6-35b-a3b-fp4"} 0.81
sglang:cache_hit_rate{model_name="qwen3.6-35b-a3b-fp4"} 0.64
sglang:prompt_tokens_total{model_name="qwen3.6-35b-a3b-fp4"} 1.0e6
sglang:time_to_first_token_seconds_bucket{le="0.5",model_name="qwen3.6-35b-a3b-fp4"} 12
python_gc_objects_collected_total{generation="0"} 123
"""


def test_prometheus_parse_keeps_engine_series_and_drops_model_labels():
    m = parse_prometheus(METRICS)
    assert m["sglang:num_running_reqs"] == 7.0
    assert m["sglang:prompt_tokens_total"] == 1e6
    assert m['sglang:time_to_first_token_seconds_bucket{le="0.5"}'] == 12
    assert not any(k.startswith("python_") for k in m)


def _ev(t0, s, **kw):
    return json.dumps({"timestamp": (t0 + dt.timedelta(seconds=s)).isoformat(timespec="seconds"), **kw})


@pytest.fixture
def run_dir(tmp_path):
    t0 = dt.datetime(2026, 12, 3, 10, 0, tzinfo=dt.timezone.utc)
    logs = tmp_path / "madsServe_logs"
    for k, shift in ((0, 0), (1, 5)):
        d = logs / str(k)
        d.mkdir(parents=True)
        lines = [_ev(t0, shift, event="run_start", workdir="/app")]
        prompt, s = 9000, shift
        for i in range(4):
            s += 10  # model call
            lines.append(_ev(t0, s, event="api_request", iteration=i + 1, model_id="m", prompt_tokens=prompt,
                             completion_tokens=300, total_tokens=prompt + 300))
            s += 20  # tools
            lines.append(_ev(t0, s, event="tool_result", iteration=i + 1, tool_name="bash", result="", is_error=False))
            prompt += 300 + 1200
        lines.append(_ev(t0, s + 1, event="run_end", reason="done", num_iterations=4))
        (d / "run.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    base = t0.timestamp()
    with open(tmp_path / "metrics.jsonl", "w", encoding="utf-8") as fh:
        for i in range(14):
            fh.write(json.dumps({"t": base + 10 * i, "m": {
                "sglang:num_running_reqs": 2.0, "sglang:num_queue_reqs": 0.0, "sglang:token_usage": 0.5,
                "sglang:cache_hit_rate": 0.8, "sglang:prompt_tokens_total": 10000.0 * i,
                "sglang:cached_tokens_total": 8000.0 * i, "sglang:generation_tokens_total": 150.0 * i}}) + "\n")
        fh.write(json.dumps({"t": base + 141, "error": "URLError: refused"}) + "\n")
    (tmp_path / "run_all_results.md").write_text("# Evaluation results\n\n1/2 passed\n", encoding="utf-8")
    return tmp_path


def test_trace_stats_reconstructs_the_turn_loop(run_dir):
    reqs = trace_stats.load_requests(str(run_dir / "madsServe_logs"))
    s = trace_stats.summarize(reqs)
    assert s["requests"] == 8 and s["tasks"] == 2
    assert s["request_span_s"]["p50"] == 10 and s["tool_s_per_turn"]["p50"] == 20
    # each later request resends everything the previous one had: prompt + its completion
    assert 0.5 < s["prefix_reuse_share"] < 0.8
    assert s["new_tokens_per_request"]["p50"] == 1200
    b = s["bench_serving"]
    assert b["gsp-num-groups"] == 2 and b["gsp-question-len"] == 1200 and b["gsp-output-len"] == 300


def test_summary_row_and_plot(run_dir, tmp_path):
    row = summarize_run.row(str(run_dir))
    head = dict(zip(summarize_run.HEAD, row))
    assert head["solved"] == "1/2" and head["requests"] == "8"
    assert head["prompt Mtok"] == "0.13" and head["computed Mtok"] == "0.03"  # 130k sent, 26k recomputed
    assert head["hit rate"] == "0.80"
    out = tmp_path / "run.png"
    assert plot_run.main([str(run_dir / "metrics.jsonl"), "--logs", str(run_dir / "madsServe_logs"),
                          "-o", str(out)]) == 0
    assert out.stat().st_size > 10_000


def test_compare_bench_table(tmp_path):
    for v, thr in (("00-basic", 100.0), ("10-lpm", 125.0)):
        d = tmp_path / v
        d.mkdir()
        (d / "agentlike.jsonl").write_text(json.dumps({"request_throughput": 1.0, "output_throughput": thr,
                                                        "median_ttft_ms": 900, "p99_ttft_ms": 4000,
                                                        "median_itl_ms": 20.0, "median_e2e_latency_ms": 9000}) + "\n")
    t = compare_bench.table(str(tmp_path))
    assert "| 10-lpm | agentlike |" in t and "+25.0%" in t
