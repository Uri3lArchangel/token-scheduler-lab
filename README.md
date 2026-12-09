# Token Scheduler Lab

A deterministic, dependency-free simulation of iteration-level scheduling for an LLM serving queue. It explores what happens when decode, prefill, and newly arriving requests contend for a fixed token budget. **It does not load a model, perform inference, allocate a real KV cache, or benchmark a GPU.**

## Run it

Python 3.10+; published figures use CPython 3.12.

```sh
python3 scheduler.py --profile steady --seed 73 --count 240
python3 scheduler.py --profile burst --seed 73 --count 240
python3 scheduler.py --profile burst --seed 73 --count 240 --kv-tokens 2000
python3 scheduler.py --trace demo.jsonl --detail
python3 scheduler.py --trace demo.jsonl --ttft-slo-ms 15 --end-to-end-slo-ms 80
python3 -m unittest -v
```

The CLI prints deterministic JSON. A trace is one object per line, with a unique `id`, nonnegative integer `arrival_ms`, and positive integers `prompt_tokens` and `output_tokens`. Same-time requests preserve input order. See `python3 scheduler.py --help` for capacity and policy controls.

## Scheduling model

- **FIFO baseline:** admit in arrival order, spend the batch budget on the oldest pending prefill first, then decode. Both policies share the same round-robin decode queue and allow at most one output token per active request per iteration.
- **Decode-first:** spend this iteration's budget on ready decodes first, then round-robin prompt chunks. If the waiting head cannot reserve capacity, look ahead a bounded number of requests and admit a fitting candidate. An older blocked request may be bypassed no more than its configured limit.
- **Backpressure:** arrivals observed at an iteration boundary enter a bounded waiting queue before admissions. Queue overflow and oversized reservations have distinct reject reasons. Active slots and the sum of reserved prompt plus requested output tokens are capped. Reservations are deliberately conservative and released only on completion. Newly prefilled requests cannot decode until a later iteration.
- **Synthetic clock:** a batch takes `1 + ceil(prefill_tokens / 32) + ceil(decode_tokens / 8)` simulated ms. Idle time advances directly to the next arrival. A completed request's first token and finish are recorded at the corresponding batch boundary. No real wall-clock rates are implied.
- **Metrics:** nearest-rank p50/p95 time to first token (TTFT) and end-to-end latency include queueing, and are computed only over completions. The report includes rejections, output-token throughput over first arrival to drain, peak resource use, and p50 paired deltas over the **same** requests completed by both policies. Missing latency populations report `null`. Optional `--ttft-slo-ms` and `--end-to-end-slo-ms` set inclusive service-level targets. A request counts toward goodput only if it completes and meets every configured target. The report gives the count, its fraction of **all** offered requests (including rejects), and completions meeting the targets per simulated second over the same horizon as throughput. An all-rejected workload has zero goodput, not a perfect score.

## Reproducible observations

Seed 73, 240 requests, FIFO versus decode-first. Rates are generated output tokens per **simulated** second.

| Workload | Completed F / D | Rejected F / D | p95 TTFT (ms) F / D | p95 end-to-end (ms) F / D | Output tokens/s F / D |
|---|---:|---:|---:|---:|---:|
| Steady, 6,144 KV units | 240 / 240 | 0 / 0 | 35 / 75 | 200 / 199 | 740.009 / 738.991 |
| Burst, 6,144 KV units | 99 / 101 | 141 / 139 | 901 / 938 | 1,106 / 1,103 | 1,758.523 / 1,743.363 |
| Burst, 2,000 KV units | 97 / 95 | 143 / 145 | 983 / 1,074 | 1,136 / 1,157 | 1,638.354 / 1,492.260 |

Decode-first shortened the first-token time for one hand-computed short request from 24 to 5 simulated ms during competing prefill. It did **not** dominate in the measured burst scenarios. In the 6,144-unit burst, the median TTFT improved by 9 ms on the 93 shared completions, while p95 on each policy's own population was worse. At 2,000 units the policy hit its three-bypass cap and completed fewer requests. These observations are properties of the workloads, timing function, and policies, not claims about real serving systems.

The test suite checks the explicit timeline, fairness and resource conservation across 48 seeded policy runs, same-workload reproducibility, malformed input and real CLI output. This lab uses full reservations instead of paged allocation; it does not model hardware kernels, attention costs, decode-length estimation, cancellation, prefix caching, preemption, or distributed serving.

Background reading: [Orca: A Distributed Serving System for Transformer-Based Generative Models](https://www.usenix.org/conference/osdi22/presentation/yu), for the concept of iteration-level scheduling. This is not a reproduction of Orca.
