# Local prediction benchmark

## Run the benchmark

Use Linux x86-64 and CPython 3.13. Run these commands from the repository root after training or with a compatible trusted model at `models/churn_pipeline.joblib`. Leave port 18080 free. The commands work in fish and Bash.

```sh
python3.13 -m venv /tmp/churn-serving
python3.13 -m venv /tmp/churn-load
/tmp/churn-serving/bin/python -m pip install --require-hashes -r requirements.lock
/tmp/churn-load/bin/python -m pip install --require-hashes -r load_tests/requirements.lock
/tmp/churn-serving/bin/python load_tests/run.py /tmp/churn-load/bin/locust
```

The runner creates a temporary copy of the API and model, generates a disposable API key and starts one Uvicorn worker on loopback. It raises the rate limit only for that child process. The production service, production key and normal prediction logs are untouched. The test sends 10 warmup predictions, then runs three consecutive 30-second Locust windows with 5, 10 and 20 simultaneous clients. Each client repeats one example customer with no think time. Locust and the server share the host. Each request has a 10-second timeout.

## Test objectives

For each window, the target is p95 response time at most 250 ms and a failure rate below 1%. A timeout, HTTP status other than 200, invalid prediction, out-of-range probability or wrong model version counts as a failure. The runner exits nonzero if any window misses either target, no requests complete or Locust reports a failure. Retain the CSV files in `logs/load-*/` to compare releases. The benchmark runs on demand, independently of CI.

These are short local performance objectives. A production SLO would require field measurements over an agreed observation period. Latency includes HTTP and inference. The API CPU figure uses process CPU time divided by elapsed time including Locust startup and shutdown. 100% represents one logical core. Linux RSS is the highest process memory usage since the server started, so later windows include earlier peaks.

## Measured baseline

Linux x86-64 workspace on a shared AMD EPYC 7763 host, CPython 3.13.5, Locust 2.48.0. This run used the locked serving environment directly, without a Docker daemon. The model SHA-256 begins with `95999703276e`. These results describe this machine and workload only. The first exploratory run overlapped other checks and exposed a shutdown timeout. The table uses the subsequent isolated run after correcting cleanup.

| Clients | Requests | Failures | Failure rate | Requests/s | p50 ms | p95 ms | p99 ms | CPU | Peak MiB | Result |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 5 | 98 | 0 | 0.00% | 3.50 | 820 | 6800 | 9265 | 101.3% | 168.9 | MISS |
| 10 | 268 | 0 | 0.00% | 8.89 | 1000 | 1900 | 2700 | 113.0% | 170.3 | MISS |
| 20 | 210 | 0 | 0.00% | 6.71 | 2400 | 6200 | 7000 | 110.7% | 172.5 | MISS |

All three windows missed the latency objective. The non-monotonic latency and throughput values illustrate why a single short run on a shared host cannot establish capacity. Repeat each window on a quiet machine before using this baseline for capacity planning.
