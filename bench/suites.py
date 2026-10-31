"""Benchmark suites: one axis at a time from a baseline, not the full grid.

Baseline: 6 cameras, batch 8, 4 workers, prefetch 2, 50 ms GPU step, shuffled, decoded,
local disk. Each suite varies one thing so every difference has one cause.
"""

READERS = ["parquet_map", "parquet_stream", "wds", "lance"]
# formats/<version>/<variant> each reader uses unless a config sets "variant"
DEFAULT_VARIANT = {"parquet_map": "parquet-zstd", "parquet_stream": "parquet-zstd",
                   "wds": "wds", "lance": "lance"}
BASE = {"cameras": 6, "batch_size": 8, "num_workers": 4, "prefetch_factor": 2,
        "step_ms": 50.0, "n_batches": 100}


def _grid(axis: str, values: list, readers=READERS, **extra) -> list[dict]:
    return [{**BASE, **extra, "reader": r, axis: v} for r in readers for v in values]


SUITES = {
    # seconds per config: proves the plumbing, not a measurement. One camera, unshuffled:
    # shuffled ParquetMap reads a whole ~128 MB row group per sample and takes minutes.
    "smoke": [{**BASE, "reader": r, "num_workers": 2, "n_batches": 3, "warmup_batches": 1,
               "cameras": 1, "shuffle": False} for r in READERS],
    "baseline": [{**BASE, "reader": r} for r in READERS],
    # parquet_map at x16 holds whole decoded row groups per worker: 19 GB PSS at 2 workers,
    # ~27 GB at 4, so 4+ exhausts a 31 GB VM. It stops at 2; the others go to 8.
    "workers": _grid("num_workers", [0, 1, 2, 4, 8], readers=READERS[1:])
               + _grid("num_workers", [0, 1, 2], readers=["parquet_map"]),
    "step": _grid("step_ms", [0.0, 10.0, 50.0, 200.0]),
    # Column projection: Parquet/Lance read one camera's column; WebDataset reads all six
    "cameras": _grid("cameras", [1, 6]),
    # Fetch-only vs full decode: separates I/O stalls from CPU (decode) stalls
    "fetch_vs_prep": _grid("decode", [False, True]),
    # Not parquet_map: deeper prefetch adds memory it doesn't have, to a reader at ~9 samples/s
    "prefetch": _grid("prefetch_factor", [2, 4, 8], readers=READERS[1:]),
    # Worker start-up cost; Lance needs forkserver/spawn, so what does that cost the others?
    "mp_context": _grid("mp_context", ["fork", "forkserver", "spawn"],
                        readers=["parquet_stream", "wds"]),
    # The fix for decode-bound loading: PIL vs libjpeg-turbo in the workers vs nvJPEG on the
    # GPU, at the baseline step and at step 0 (how fast can the loader alone go?)
    "decoder": [{**BASE, "reader": r, "decoder": d, "step_ms": s}
                for r in READERS[1:] for d in ["pil", "turbo", "nvjpeg"] for s in [50.0, 0.0]],
    # nvJPEG decode serial vs overlapped with the step (a decode thread on its own stream)
    "overlap": _grid("overlap_decode", [False, True], readers=READERS[1:], decoder="nvjpeg"),
    # The fixed pipeline across step times (50 ms is in "overlap"): bench.plots' dashed lines
    "fixed_step": _grid("step_ms", [0.0, 10.0, 200.0], readers=READERS[1:], decoder="nvjpeg",
                        overlap_decode=True),
    # M2b: a real training step instead of the spin. ResNet-18 (~53 ms alone, M2's 50 ms
    # step) across the decoder fixes; ResNet-50 (~160 ms alone) to show when the loader stops
    # mattering. WebDataset only: M2 showed the streaming formats tie.
    "real_model": [{**BASE, "reader": "wds", "model": m, **d}
                   for m, ds in [("bev_r18", [{"decoder": "pil"}, {"decoder": "turbo"},
                                              {"decoder": "nvjpeg"},
                                              {"decoder": "nvjpeg", "overlap_decode": True}]),
                                 ("bev_r50", [{"decoder": "pil"},
                                              {"decoder": "nvjpeg", "overlap_decode": True}])]
                   for d in ds],
    # Local disk vs the local S3 store (x1: the x16 sets don't fit in it twice). Fetch only at
    # the 50 ms step and at step 0 (storage's own ceiling), and the fastest full pipeline
    # (nvJPEG, overlapped): where storage could actually show.
    "storage": [{**BASE, "reader": r, "storage": st, **mode}
                for r in READERS[1:] for st in ["local", "s3"]
                for mode in [{"decode": False}, {"decode": False, "step_ms": 0.0},
                             {"decoder": "nvjpeg", "overlap_decode": True}]],
    # Shuffle off = sequential reads: the ceiling each format can reach
    "shuffle": _grid("shuffle", [False, True]),
}
