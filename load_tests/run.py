"""Run from the API environment. Pass the path to a separate Locust executable."""
import csv
import hashlib
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / "load_tests"
URL = "http://127.0.0.1:18080"
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def linux_usage(pid):
    proc = Path("/proc") / str(pid)
    if not (proc / "stat").exists():
        return None
    fields = (proc / "stat").read_text().split()
    seconds = (int(fields[13]) + int(fields[14])) / os.sysconf("SC_CLK_TCK")
    peak = next(line for line in (proc / "status").read_text().splitlines()
                if line.startswith("VmHWM:"))
    return seconds, int(peak.split()[1]) / 1024


def benchmark(server, key, version, locust, output):
    for _ in range(120):
        if server.poll() is not None:
            raise RuntimeError("Local benchmark server exited")
        try:
            with HTTP.open(URL + "/health", timeout=2) as response:
                if json.load(response)["model_version"] != version:
                    raise RuntimeError("Unexpected local model")
                break
        except OSError:
            time.sleep(0.5)
    else:
        raise RuntimeError("API did not start")

    payload = (TESTS / "customer.json").read_bytes()
    for _ in range(10):
        req = urllib.request.Request(URL + "/predict", data=payload,
                                     headers={"Content-Type": "application/json", "X-API-Key": key})
        with HTTP.open(req, timeout=10) as response:
            if json.load(response)["model_version"] != version:
                raise RuntimeError("Wrong response during warmup")

    passed = True
    for users in (5, 10, 20):
        prefix = output / str(users)
        start = time.monotonic()
        before = linux_usage(server.pid)
        result = subprocess.run([
            locust, "-f", str(TESTS / "locustfile.py"), "--headless",
            "--users", str(users), "--spawn-rate", str(users), "--run-time", "30s",
            "--csv", str(prefix), "--only-summary", "--stop-timeout", "10",
        ], cwd=output,
            env=dict(os.environ, BENCH_KEY=key, BENCH_VERSION=version))
        after = linux_usage(server.pid)
        if before and after:
            cpu = (after[0] - before[0]) / (time.monotonic() - start)
            print(f"Server CPU {cpu:.1%} of one core, process peak RSS {after[1]:.1f} MiB")
        with Path(f"{prefix}_stats.csv").open() as stream:
            row = next(r for r in csv.DictReader(stream) if r["Name"] == "Aggregated")
        count = int(row["Request Count"])
        ok = (count > 0 and int(row["Failure Count"]) / count < 0.01
              and float(row["95%"]) <= 250 and result.returncode == 0)
        print(f"{users} users: {'PASS' if ok else 'MISS'}", flush=True)
        passed &= ok
    return passed


def main():
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python load_tests/run.py /path/to/locust")
    locust = str(Path(sys.argv[1]).resolve(strict=True))
    output = ROOT / "logs" / time.strftime("load-%Y%m%d-%H%M%S")
    output.mkdir(parents=True)
    print(f"Results: {output}", flush=True)
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        shutil.copytree(ROOT / "app", work / "app", ignore=shutil.ignore_patterns("__pycache__"))
        (work / "models").mkdir()
        model = Path("models/churn_pipeline.joblib")
        shutil.copyfile(ROOT / model, work / model)
        version = hashlib.sha256((work / model).read_bytes()).hexdigest()
        key = secrets.token_hex(24)
        server = subprocess.Popen([
            sys.executable, "-m", "uvicorn", "app.main:app", "--workers", "1",
            "--host", "127.0.0.1", "--port", "18080", "--no-access-log",
        ], cwd=work, env=dict(os.environ, API_KEY=key, RATE_LIMIT_REQUESTS="100000",
                             RATE_LIMIT_WINDOW_SECONDS="1", TRUSTED_PROXY_COUNT="0"))
        try:
            return benchmark(server, key, version, locust, output)
        finally:
            server.terminate()
            try:
                server.wait(timeout=20)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
