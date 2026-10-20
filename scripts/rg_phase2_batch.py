# Evaluation tooling only; excluded from the installed embedding package.
"""Owned serial process runner; durable PIDs and conservative budget accounting."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from rg_phase2_data import dump


def main(root):
    runs = root / "phase2/runs"
    timings = []
    for key in [
        "production",
        "granite",
        "sphilberta",
        "e5-instruct",
        "bge-m3",
        "qwen-0.6b",
    ]:
        if (
            sum(t["gpu_encode_seconds"] for t in timings)
            > (90 if key == "qwen-0.6b" else 110) * 60
        ):
            break
        result = runs / key / "run.json"
        retained_vectors = all(
            (runs / key / f"{variant}-vectors.npy").exists()
            for variant in ["raw", "expanded"]
        )
        if (
            result.exists()
            and retained_vectors
            and "cpu" in json.loads(result.read_text(encoding="utf-8"))
        ):
            timings.append(json.loads(result.read_text(encoding="utf-8")))
            continue
        start = time.perf_counter()
        with (root / f"phase2/{key}.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(
                [
                    sys.executable,
                    str(Path(__file__).with_name("rg_phase2_run.py")),
                    "--root",
                    str(root),
                    "--model",
                    key,
                ],
                stdout=log,
                stderr=log,
            )
            dump(
                root / "phase2/active-process.json",
                {"pid": process.pid, "model": key, "command": "rg_phase2_run.py"},
            )
            print(f"started {key}, PID {process.pid}", flush=True)
            code = process.wait()
        if code:
            raise RuntimeError(f"{key} exited {code}; inspect its log before any retry")
        record = json.loads(result.read_text(encoding="utf-8"))
        record["process_wall_seconds"] = time.perf_counter() - start
        timings.append(record)
        dump(root / "phase2/timings.json", timings)
        print(
            f"finished {key}: {record['gpu_encode_seconds']:.1f} encoding seconds",
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, type=Path)
    main(p.parse_args().root.resolve())
