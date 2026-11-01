"""CLIP ViT-B/32 embeddings of every keyframe camera image, stored in Lance.

    uv run python -m mining.embed            # from $DUCKDB_PATH / $NUSCENES_ROOT

One row per (keyframe, camera): sample token, scene, camera, and a unit-norm 512-d
embedding. JPEGs are decoded on the GPU with nvJPEG, M2's fix: the loader workers only read
bytes. Each image is resized to 224 px high and split into two 224 x 224 halves side by
side, whose embeddings are averaged: a single centre crop of a 1600 x 900 frame would throw
away the left and right thirds, which is where pedestrians on the kerb are.

Output: $DATA_OUT/mining/<db>/clip.lance. Images whose files aren't on disk yet are
skipped and counted; re-running adds only missing (sample, camera) pairs.
"""

import argparse
import functools
import os
import threading
import time
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa
import torch
from dotenv import load_dotenv
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

MODEL, PRETRAINED = "ViT-B-32", "openai"
CAMERAS = ["CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT",
           "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT"]
MEAN = (0.48145466, 0.4578275, 0.40821073)  # CLIP's normalization
STD = (0.26862954, 0.26130258, 0.27577711)
SCHEMA = pa.schema([("sample_token", pa.string()), ("scene_name", pa.string()),
                    ("camera", pa.string()), ("embedding", pa.list_(pa.float32(), 512))])


def out_path(db: str) -> Path:
    return Path(os.environ["DATA_OUT"]) / "mining" / Path(db).stem / "clip.lance"


def images(con) -> list[tuple[str, str, str, str]]:
    """(sample_token, scene, camera, path) for every keyframe camera image."""
    return con.execute("""
        select sample_token, scene_name, channel, filename from intermediate.int_sensor_frames
        where is_key_frame and channel in (select unnest(?)) order by scene_name, timestamp_us, channel
    """, [CAMERAS]).fetchall()


class Jpegs(Dataset):
    def __init__(self, items, root: Path):
        self.items, self.root = items, root

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return torch.frombuffer(bytearray((self.root / self.items[i][3]).read_bytes()), dtype=torch.uint8)


def preprocess(imgs: list[torch.Tensor]) -> torch.Tensor:
    """uint8 CHW on the GPU -> (2N, 3, 224, 224): the two halves of each frame."""
    mean = torch.tensor(MEAN, device="cuda")[:, None, None]
    std = torch.tensor(STD, device="cuda")[:, None, None]
    out = []
    for im in imgs:
        x = im.float().div(255)
        h, w = x.shape[1:]
        x = F.interpolate(x[None], size=(224, round(w * 224 / h)), mode="bilinear",
                          antialias=True, align_corners=False)[0]
        W = x.shape[2]
        out += [x[:, :, :224], x[:, :, W - 224:]]  # left and right halves (they overlap)
    return (torch.stack(out) - mean) / std


def main(argv=None) -> None:
    load_dotenv()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--db", default=os.environ.get("DUCKDB_PATH"))
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)
    import lance
    import open_clip
    from torchvision.io import decode_jpeg

    root = Path(os.environ["NUSCENES_ROOT"])
    out = out_path(args.db)
    with duckdb.connect(args.db, read_only=True) as con:
        items = images(con)
    done = set()
    if out.exists():
        t = lance.dataset(str(out)).to_table(columns=["sample_token", "camera"])
        done = set(zip(t.column("sample_token").to_pylist(), t.column("camera").to_pylist()))
    todo = [x for x in items if (x[0], x[2]) not in done and (root / x[3]).is_file()]
    print(f"{len(items)} keyframe images; {len(done)} embedded; {len(todo)} to do; "
          f"{len(items) - len(done) - len(todo)} not on disk yet", flush=True)
    if not todo:
        return

    model, _, _ = open_clip.create_model_and_transforms(MODEL, pretrained=PRETRAINED)
    model = model.cuda().eval().half()
    loader = DataLoader(Jpegs(todo, root), batch_size=args.batch_size, num_workers=args.workers,
                        collate_fn=list, pin_memory=False)
    writer_lock, pending = threading.Lock(), []
    t0, n = time.perf_counter(), 0

    def flush(final=False):
        nonlocal pending
        with writer_lock:
            if pending and (final or len(pending) >= 20_000):
                table = pa.Table.from_pylist(pending, schema=SCHEMA)
                lance.write_dataset(table, str(out), mode="append" if out.exists() else "create")
                pending = []

    with torch.no_grad():
        for b, jpegs in enumerate(loader):
            decoded = decode_jpeg(jpegs, device="cuda")
            x = preprocess(decoded).half()
            emb = model.encode_image(x).float()
            emb = F.normalize(emb.view(len(jpegs), 2, -1).mean(1), dim=1).cpu().numpy()
            for k, e in enumerate(emb):
                tok, scene, cam, _ = todo[n + k]
                pending.append({"sample_token": tok, "scene_name": scene, "camera": cam,
                                "embedding": e.astype(np.float32)})
            n += len(jpegs)
            flush()
            if b % 50 == 0:
                print(f"{n}/{len(todo)} images, {n / (time.perf_counter() - t0):.0f} img/s", flush=True)
    flush(final=True)
    print(f"done: {n} images in {time.perf_counter() - t0:.0f} s -> {out}")


@functools.cache
def _text_model():
    """Loaded once per process: the viewer's search box calls text_embedding per query."""
    import open_clip
    model, _, _ = open_clip.create_model_and_transforms(MODEL, pretrained=PRETRAINED)
    return model, open_clip.get_tokenizer(MODEL)


def text_embedding(queries: list[str]) -> np.ndarray:
    """Unit-norm CLIP text embeddings, for search (mining.search)."""
    model, tok = _text_model()
    with torch.no_grad():
        e = model.encode_text(tok(queries)).float()
    return F.normalize(e, dim=1).numpy()


if __name__ == "__main__":
    main()
