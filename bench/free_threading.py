"""Compare two installed release wheels on the same fixed number of independent calls.

Run with a regular and a free-threaded interpreter, each with NumPy and the
corresponding wheel installed. Each sample starts a fresh process. Example:

    python bench/free_threading.py /path/to/python3.15 /path/to/python3.15t > results.json
"""
import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time


def measure(workers):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    import numpy as np
    from batch_metrics import _batches, GT, DT
    from ultrafast_pycocotools import COCO, COCOeval, mask
    from ultrafast_pycocotools.metrics import detection_metrics

    def evaluate(kind):
        gt = COCO(str(GT), verbose=False)
        dt = gt.loadRes(str(DT))
        COCOeval(gt, dt, kind, print_function=lambda *_: None).run()

    def work(kind):
        if kind == "mask":
            plane = np.asfortranarray(np.random.default_rng(9).random((512, 512)) < .1,
                                      dtype=np.uint8)
            return lambda: mask.encode(plane)
        if kind == "batch":
            inputs = _batches()["detector/16img"]
            return lambda: detection_metrics(*inputs, box_format="xywh")
        return lambda: evaluate(kind)

    result = {}
    for kind, count in (("bbox", 16), ("segm", 12), ("batch", 400), ("mask", 256)):
        ready = Barrier(workers + 1, timeout=30)
        go = Barrier(workers + 1, timeout=30)

        def run():
            fn = work(kind)
            fn()
            ready.wait()
            go.wait()
            for _ in range(count // workers):
                fn()

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(run) for _ in range(workers)]
            ready.wait()
            wall, cpu = time.perf_counter(), time.process_time()
            go.wait()
            for future in futures:
                future.result()
            result[kind] = [1000 * (time.perf_counter() - wall), 1000 * (time.process_time() - cpu)]
    return {"gil": sys._is_gil_enabled(), "numpy": np.__version__, "python": sys.version,
            "ms": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("regular")
    parser.add_argument("threaded")
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()
    raw = {}
    configs = [(rayon, workers, name, py) for rayon in (1, 2) for workers in (1, 2, 4)
               for name, py in (("3.15", args.regular), ("3.15t", args.threaded))]
    for i in range(args.rounds):
        for rayon, workers, name, py in configs[::(-1 if i % 2 else 1)]:
            key = f"{name}/rayon{rayon}/workers{workers}"
            env = dict(os.environ, RAYON_NUM_THREADS=str(rayon), OPENBLAS_NUM_THREADS="1")
            sample = json.loads(subprocess.check_output(
                [py, str(Path(__file__).resolve()), "--worker", str(workers)], env=env, timeout=120))
            assert sample["gil"] == (name == "3.15")
            raw.setdefault(key, []).append(sample)
        print(f"Round {i + 1} complete", file=sys.stderr)
    medians = {key: {task: [round(statistics.median(s["ms"][task][j] for s in samples), 3)
                             for j in range(2)] for task in samples[0]["ms"]}
               for key, samples in raw.items()}
    print(json.dumps({"median_wall_cpu_ms": medians, "runs": raw}, indent=2))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        print(json.dumps(measure(int(sys.argv[2]))))
    else:
        main()
