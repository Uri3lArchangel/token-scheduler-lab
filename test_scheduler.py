import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from scheduler import Config, Request, compare, simulate, workload

ROOT = Path(__file__).resolve().parent


class ModelTests(unittest.TestCase):
    def test_hand_computed_clock_and_token_work(self):
        # Prefill 5 tokens with a size-4 budget (2+2 ms), then decode
        # one token per iteration (2+2+2 ms). Arrival is at t=20.
        r = Request("a", 20, 5, 3)
        sim = simulate([r], Config(batch_tokens=4), "fifo")
        a = sim.results[0]
        self.assertEqual((a.admitted_ms, a.first_ms, a.finish_ms), (20, 26, 30))
        self.assertEqual((sim.steps, sim.horizon_ms), (5, 10))
        self.assertEqual(sim.work["prefill_tokens"], 5)
        self.assertEqual(sim.work["decode_tokens"], 3)

    def test_round_robin_with_single_decode_slot(self):
        rows = [Request("first", 0, 1, 2), Request("second", 0, 1, 2)]
        sim = simulate(rows, Config(batch_tokens=1), "fifo")
        a, b = sim.results
        self.assertEqual((a.first_ms, b.first_ms, a.finish_ms, b.finish_ms), (6, 8, 10, 12))

    def test_prefill_interference_improves_for_ready_short_request(self):
        rows = [Request("short", 0, 4, 3), Request("large", 2, 80, 1)]
        run = compare(rows, Config(batch_tokens=8, chunk_tokens=8), detail=True)
        short = run["per_request"][0]
        self.assertEqual(short["decode_first"]["first_token_ms"], 5)
        self.assertEqual(short["fifo"]["first_token_ms"], 24)

    def test_bypass_is_bounded_and_cannot_strand_head(self):
        rows = [Request("active", 0, 1, 8), Request("head", 0, 10, 1)]
        rows += [Request(f"tail-{i}", 0, 1, 1) for i in range(5)]
        cfg = Config(kv_tokens=12, active_limit=4, max_bypass=1, batch_tokens=8)
        a, b = (simulate(rows, cfg, p) for p in ("fifo", "decode-first"))
        self.assertEqual(b.results[1].bypasses, 1)
        self.assertLess(b.results[2].admitted_ms, b.results[1].admitted_ms)
        self.assertGreaterEqual(b.results[3].admitted_ms, b.results[1].admitted_ms)
        self.assertEqual(a.results[1].bypasses, 0)
        self.assertTrue(all(s.finish_ms is not None for s in b.results))

    def test_zero_bypasses_restores_strict_admission_order(self):
        rows = [Request("active", 0, 1, 8), Request("head", 0, 10, 1),
                Request("tail", 0, 1, 1)]
        run = simulate(rows, Config(kv_tokens=12, max_bypass=0), "decode-first")
        self.assertEqual(run.work["max_bypasses"], 0)
        self.assertLessEqual(run.results[1].admitted_ms, run.results[2].admitted_ms)

    def test_reason_and_bounds(self):
        rows = [Request("large", 0, 99, 1), Request("ok", 0, 2, 2),
                Request("overflow", 0, 1, 1)]
        results = compare(rows, Config(kv_tokens=16, queue_limit=1))
        for p in ("fifo", "decode_first"):
            self.assertEqual(results[p]["completed"], 1)
            self.assertEqual(results[p]["rejection_reasons"],
                             {"queue_full": 1, "request_exceeds_kv_budget": 1})
            self.assertEqual(results[p]["peaks"]["queue"], 1)
        self.assertEqual(results["paired"]["completed_by_both"], 1)

    def test_more_than_twenty_seeded_configurations(self):
        for i in range(24):
            cfg = Config(batch_tokens=i+1, active_limit=1+i%7, kv_tokens=95+i*7,
                         queue_limit=1+i%9, chunk_tokens=1+i%11, lookahead=1+i%8,
                         max_bypass=i%4)
            rows = workload(i, 90, "burst" if i % 2 else "steady")
            for policy in ("fifo", "decode-first"):
                with self.subTest(seed=i, policy=policy):
                    sim = simulate(rows, cfg, policy)
                    done = [s for s in sim.results if s.finish_ms is not None]
                    self.assertEqual(len(sim.results), len(rows))
                    for s in sim.results:
                        if s.reject_reason:
                            self.assertIsNone(s.admitted_ms)
                            self.assertIsNone(s.first_ms)
                            self.assertIsNone(s.finish_ms)
                        else:
                            self.assertLessEqual(s.request.arrival_ms, s.admitted_ms)
                            self.assertLess(s.admitted_ms, s.first_ms)
                            self.assertLessEqual(s.first_ms, s.finish_ms)
                            self.assertEqual((s.prefill, s.decode), (0, 0))
                    self.assertEqual(sim.work["prefill_tokens"],
                                     sum(s.request.prompt_tokens for s in done))
                    self.assertEqual(sim.work["decode_tokens"],
                                     sum(s.request.output_tokens for s in done))
                    self.assertLessEqual(sim.peaks["queue"], cfg.queue_limit)
                    self.assertLessEqual(sim.peaks["active"], cfg.active_limit)
                    self.assertLessEqual(sim.peaks["kv_tokens"], cfg.kv_tokens)
                    self.assertLessEqual(sim.peaks["batch_tokens"], cfg.batch_tokens)
                    self.assertLessEqual(sim.work["max_bypasses"], cfg.max_bypass)

    def test_empty_completion_population_measurements_are_null(self):
        run = compare([Request("big", 1, 100, 1)], Config(kv_tokens=2))
        self.assertIsNone(run["fifo"]["time_to_first_token_ms"]["p95"])
        self.assertEqual(run["decode_first"]["output_tokens_per_sim_second"], 0)
        self.assertIsNone(run["paired"]["ttft_delta_decode_first_minus_fifo_ms_p50"])


class CliTests(unittest.TestCase):
    @staticmethod
    def run_cli(*args):
        return subprocess.run([sys.executable, str(ROOT / "scheduler.py"), *args],
                              cwd=ROOT, capture_output=True, text=True, check=False)

    def test_benchmark_repeatable_and_paired(self):
        args = ("--profile", "burst", "--seed", "73", "--count", "240")
        first = self.run_cli(*args)
        second = self.run_cli(*args)
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertEqual(first.stdout, second.stdout)
        out = json.loads(first.stdout)
        self.assertEqual((out["fifo"]["completed"], out["decode_first"]["completed"]), (99, 101))
        self.assertEqual(out["paired"]["completed_by_both"], 93)

    def test_trace_detail(self):
        p = self.run_cli("--trace", "demo.jsonl", "--detail")
        self.assertEqual(p.returncode, 0, p.stderr)
        output = json.loads(p.stdout)
        self.assertEqual(len(output["per_request"]), 4)
        self.assertEqual(output["per_request"][0]["id"], "long")
        self.assertEqual(output["paired"]["completed_by_both"], 4)

    def test_slo_goodput_counts_joint_bounds_and_does_not_hide_rejections(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "slo.jsonl"
            records = [dict(id="ok", arrival_ms=20, prompt_tokens=5, output_tokens=3),
                       dict(id="rejected", arrival_ms=20, prompt_tokens=99, output_tokens=1)]
            trace.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
            args = ("--trace", str(trace), "--batch-tokens", "4", "--kv-tokens", "10")
            passes = self.run_cli(*args, "--ttft-slo-ms", "6", "--end-to-end-slo-ms", "10")
            self.assertEqual(passes.returncode, 0, passes.stderr)
            report = json.loads(passes.stdout)
            self.assertEqual(report["slo_thresholds_ms"], {"time_to_first_token": 6, "end_to_end": 10})
            for policy in ("fifo", "decode_first"):
                self.assertEqual(report[policy]["slo"], {
                    "met": 1, "completed_but_missed": 0, "fraction_of_all_requests": .5,
                    "goodput_requests_per_sim_second": 100.,
                })
            misses = self.run_cli(*args, "--ttft-slo-ms", "6", "--end-to-end-slo-ms", "9")
            self.assertEqual(misses.returncode, 0, misses.stderr)
            self.assertEqual(json.loads(misses.stdout)["fifo"]["slo"]["completed_but_missed"], 1)

    def test_slo_goodput_is_zero_without_completions(self):
        run = compare([Request("big", 20, 100, 1)], Config(kv_tokens=2), ttft_slo_ms=100)
        self.assertEqual(run["fifo"]["slo"], {
            "met": 0, "completed_but_missed": 0, "fraction_of_all_requests": 0.,
            "goodput_requests_per_sim_second": 0.,
        })
        self.assertIsNone(run["slo_thresholds_ms"]["end_to_end"])

    def test_invalid_slo_fails_without_partial_output(self):
        result = self.run_cli("--ttft-slo-ms", "0")
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, "")
        self.assertIn("positive integer", result.stderr)

    def test_invalid_trace_and_config_fail_without_partial_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "bad.jsonl"
            file.write_text('{"id":"r1","arrival_ms":true,"prompt_tokens":2,"output_tokens":1}\n',
                            encoding="utf-8")
            result = self.run_cli("--trace", str(file))
        self.assertEqual(result.returncode, 2)
        self.assertIn("arrival_ms", result.stderr)
        self.assertEqual(result.stdout, "")
        bad_flag = self.run_cli("--batch-tokens", "0")
        self.assertEqual(bad_flag.returncode, 2)
        self.assertIn("batch_tokens", bad_flag.stderr)


if __name__ == "__main__":
    unittest.main()
