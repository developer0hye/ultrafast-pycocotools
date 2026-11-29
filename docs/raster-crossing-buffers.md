# Polygon rasterization scratch buffers

The streaming rasterizer appends each column-major crossing directly. This
removes the separate horizontal and vertical crossing buffers and the pass
that combined them. Wrapping arithmetic, crossing order, sorting and run
construction are unchanged. The pre-streaming Rust oracle still checks the
result independently.

## Measurement

Baseline is the ARM64 parity fix at `f1ffd64`, with the same polygon rounding
as this revision. Both variants used release builds, CPython 3.15.0, NumPy
2.5.5, macOS 27.2.1 ARM64, and two Rayon threads. The evaluator ran on all
5,000 COCO val2017 images with 37,504 synthetic predictions from
`bench/make_dets.py --segm --seed 1234`. Predictions and ground truth were
identical across variants. Wall time and CPU time cover `COCOeval.run()` after
loading the input handles. Peak RSS covers the process.

| Metric | Baseline | Direct crossing indices |
| --- | ---: | ---: |
| Wall time, median of nine fresh processes | 223.81 ms | 218.79 ms |
| CPU time, median of nine fresh processes | 412.53 ms | 402.59 ms |
| Process peak RSS, median | 137.80 MiB | 137.61 MiB |
| Rust allocator peak above pre-run live memory | 53,448,754 B | 53,427,442 B |
| Total Rust allocation volume during evaluation | 148,784,100 B | 148,407,268 B |

The first three rows use uninstrumented builds with alternating run order.
Wall times overlapped (216–238 ms and 208–243 ms). The last two rows use five
paired runs with `alloc-stats`. The process RSS change is small relative to
the total footprint. All processes produced the same complete precision,
recall, scores and summary arrays.

- The official instances JSON has SHA-256 `e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f`.
- The synthetic predictions have SHA-256 `b93bdfba45ad28f680d897e8a883153f0f0c8272537b16c7189d09222eb2da79`.
- The concatenated output arrays have SHA-256 `24f380a47f0da548009214685e46dba6828371fc5727a71b8c34a7f126ea7b24`.
