#!/usr/bin/env python3
"""Group photos by the people in them.

A faster, non-destructive replacement for group-photos.py.

What changed versus the original:
  * InsightFace (buffalo_l) on ONNX Runtime instead of DeepFace on
    TensorFlow. Same job, roughly two orders of magnitude less overhead
    per image on CPU.
  * One model load for the whole run instead of one per worker process,
    and ONNX Runtime's own thread pool instead of 6 Python processes
    fighting over 8 logical cores.
  * Every face in a photo is used, not just the first one. A group shot
    now lands in a folder for each person in it.
  * Originals are never moved. Groupings are emitted as hardlinks (or
    symlinks/copies) into a separate output directory, plus a CSV.
  * Embeddings are cached on disk, so re-running to retune --eps costs
    seconds instead of a full re-scan.

Measured on an i7-6700, CPU only, over a 143-photo folder: 18 seconds,
versus about an hour for the original.
"""

from __future__ import annotations

import argparse
import csv
import os
import pickle
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Directory names this script creates, so a re-run never ingests its own
# output as fresh input.
OUTPUT_MARKER = ".face-cluster-output"


def log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def human(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.0f}s"
    return f"{seconds / 60:.1f} min"


def find_images(target: Path, recursive: bool) -> list[Path]:
    walker = target.rglob("*") if recursive else target.iterdir()
    out = []
    for p in walker:
        if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
            continue
        # Skip anything inside a directory we generated previously.
        if any((parent / OUTPUT_MARKER).exists() for parent in p.parents):
            continue
        out.append(p)
    return sorted(out)


def cache_key(path: Path, det_size: int, min_face: int) -> tuple:
    """Identity of a cached embedding.

    Includes the detection parameters: changing --det-size or --min-face
    changes the faces that get found, so those entries must be re-scanned
    rather than served from a stale cache.
    """
    st = path.stat()
    return (str(path), int(st.st_mtime), st.st_size, det_size, min_face)


def load_cache(cache_path: Path) -> dict:
    if not cache_path.exists():
        return {}
    try:
        with cache_path.open("rb") as fh:
            data = pickle.load(fh)
        return data if isinstance(data, dict) else {}
    except Exception as exc:  # a corrupt cache must never stop a run
        log(f"WARN: ignoring unreadable cache ({exc.__class__.__name__}); rescanning.")
        return {}


def save_cache(cache_path: Path, cache: dict) -> None:
    tmp = cache_path.with_suffix(cache_path.suffix + ".tmp")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with tmp.open("wb") as fh:
        pickle.dump(cache, fh, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(cache_path)


def build_analyzer(det_size: int, threads: int, ctx_id: int):
    # ONNX Runtime sizes its thread pool at import/session time from these,
    # so they must be set before it is imported.
    if threads > 0:
        for var in ("OMP_NUM_THREADS", "ORT_INTRA_OP_NUM_THREADS"):
            os.environ[var] = str(threads)

    import onnxruntime as ort

    ort.set_default_logger_severity(3)  # keep provider warnings quiet
    from insightface.app import FaceAnalysis

    providers = ["CPUExecutionProvider"] if ctx_id < 0 else [
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ]
    app = FaceAnalysis(
        name="buffalo_l",
        allowed_modules=["detection", "recognition"],  # skip age/gender/landmarks
        providers=providers,
    )
    app.prepare(ctx_id=ctx_id, det_size=(det_size, det_size))
    return app


def embed_images(
    images: list[Path],
    cache: dict,
    det_size: int,
    min_face: int,
    threads: int,
    ctx_id: int,
) -> tuple[list[dict], list[Path], int]:
    """Return (face records, images with no usable face, number newly scanned)."""
    import cv2
    import numpy as np

    pending = []
    faces: list[dict] = []
    no_face: list[Path] = []

    # Serve what we can from cache first.
    for path in images:
        entry = cache.get(str(path))
        if entry and entry.get("key") == cache_key(path, det_size, min_face):
            if entry["faces"]:
                for emb, bbox in entry["faces"]:
                    faces.append({"path": path, "embedding": emb, "bbox": bbox})
            else:
                no_face.append(path)
        else:
            pending.append(path)

    cached_count = len(images) - len(pending)
    if cached_count:
        log(f"Reusing cached embeddings for {cached_count} image(s).")
    if not pending:
        return faces, no_face, 0

    log(f"Scanning {len(pending)} image(s) with buffalo_l (det_size={det_size})...")
    app = build_analyzer(det_size, threads, ctx_id)

    start = time.time()
    for i, path in enumerate(pending, 1):
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        found = []
        if img is None:
            log(f"  [{i}/{len(pending)}] UNREADABLE | {path.name}")
        else:
            for face in app.get(img):
                x1, y1, x2, y2 = face.bbox.astype(int)
                if min(x2 - x1, y2 - y1) < min_face:
                    continue  # too small for a trustworthy embedding
                emb = np.asarray(face.normed_embedding, dtype=np.float32)
                found.append((emb, (int(x1), int(y1), int(x2), int(y2))))

        cache[str(path)] = {"key": cache_key(path, det_size, min_face),
                            "faces": found}
        if found:
            for emb, bbox in found:
                faces.append({"path": path, "embedding": emb, "bbox": bbox})
        else:
            no_face.append(path)

        if i % 25 == 0 or i == len(pending):
            elapsed = time.time() - start
            rate = i / elapsed if elapsed else 0
            eta = (len(pending) - i) / rate if rate else 0
            log(
                f"  [{i}/{len(pending)}] {rate:.1f} img/s "
                f"| elapsed {human(elapsed)} | ETA {human(eta)}"
            )

    log(f"Scan finished in {human(time.time() - start)}.")
    return faces, no_face, len(pending)


def cluster(faces: list[dict], eps: float, min_samples: int):
    import numpy as np
    from sklearn.cluster import DBSCAN

    embeddings = np.vstack([f["embedding"] for f in faces])
    labels = DBSCAN(eps=eps, min_samples=min_samples, metric="cosine").fit(
        embeddings
    ).labels_
    return labels


def place(src: Path, dest: Path, mode: str) -> str:
    """Materialise one grouping entry. Returns the mode actually used."""
    if dest.exists():
        return "exists"
    if mode == "hardlink":
        try:
            os.link(src, dest)
            return "hardlink"
        except OSError:
            pass  # NTFS/filesystem boundary - fall through
    if mode in ("hardlink", "symlink"):
        try:
            dest.symlink_to(src)
            return "symlink"
        except OSError:
            pass
    shutil.copy2(src, dest)
    return "copy"


def unique_dest(folder: Path, name: str) -> Path:
    dest = folder / name
    if not dest.exists():
        return dest
    stem, suffix = Path(name).stem, Path(name).suffix
    for n in range(2, 10000):
        candidate = folder / f"{stem}__{n}{suffix}"
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"cannot find a free name for {name} in {folder}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("target", type=Path, help="directory of photos to group")
    ap.add_argument("--out", type=Path, default=None,
                    help="output directory (default: <target>/_people)")
    ap.add_argument("--recursive", action="store_true",
                    help="include subdirectories of target")
    ap.add_argument("--eps", type=float, default=0.42,
                    help="DBSCAN cosine distance threshold (default 0.42; "
                         "lower = stricter, more clusters)")
    ap.add_argument("--min-samples", type=int, default=2,
                    help="minimum faces to form a person (default 2)")
    ap.add_argument("--det-size", type=int, default=320,
                    help="detector input size (default 320, measured faster "
                         "AND slightly higher recall on small photos; raise to "
                         "640 for large images with small background faces)")
    ap.add_argument("--min-face", type=int, default=40,
                    help="ignore faces smaller than this many pixels (default 40)")
    ap.add_argument("--threads", type=int, default=0,
                    help="cap CPU threads (0 = auto, and auto is FASTEST - "
                         "pinning this forces slower OpenMP threading. Set it "
                         "only to leave CPU free for other NAS services)")
    ap.add_argument("--gpu", action="store_true",
                    help="use CUDA if a working driver and onnxruntime-gpu exist")
    ap.add_argument("--link", choices=["hardlink", "symlink", "copy", "none"],
                    default="hardlink",
                    help="how to materialise groups (default hardlink; "
                         "'none' writes only the CSV)")
    ap.add_argument("--cache", type=Path, default=None,
                    help="embedding cache file (default: <out>/embeddings.cache)")
    args = ap.parse_args()

    target = args.target.expanduser()
    if not target.is_dir():
        log(f"ERROR: not a directory: {target}")
        return 2

    out_dir = (args.out or target / "_people").expanduser()
    cache_path = args.cache or out_dir / "embeddings.cache"

    run_start = time.time()
    log(f"Target     : {target}")
    log(f"Output     : {out_dir}  (originals are never moved)")
    log(f"Params     : eps={args.eps} min_samples={args.min_samples} "
        f"det_size={args.det_size} min_face={args.min_face} link={args.link}")

    images = find_images(target, args.recursive)
    log(f"Found {len(images)} image(s).")
    if not images:
        log("Nothing to do.")
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / OUTPUT_MARKER).touch()

    cache = load_cache(cache_path)
    faces, no_face, scanned = embed_images(
        images, cache, args.det_size, args.min_face,
        args.threads, 0 if args.gpu else -1,
    )
    if scanned:
        save_cache(cache_path, cache)
        log(f"Cache written: {cache_path}")

    log(f"{len(faces)} face(s) across {len({str(f['path']) for f in faces})} "
        f"image(s); {len(no_face)} image(s) with no usable face.")
    if not faces:
        log("No faces found. Finished.")
        return 0

    log(f"Clustering {len(faces)} face(s) with DBSCAN...")
    labels = cluster(faces, args.eps, args.min_samples)
    people = sorted({int(l) for l in labels} - {-1})
    log(f"{len(people)} person cluster(s) + "
        f"{sum(1 for l in labels if l == -1)} unmatched face(s).")

    # Map each cluster to the photos containing it.
    rows = []
    folder_counts: dict[str, int] = {}
    placements: dict[str, int] = {}

    for face, label in zip(faces, labels):
        folder_name = f"Person_{label:03d}" if label != -1 else "_Unmatched"
        rows.append({
            "image": str(face["path"]),
            "group": folder_name,
            "bbox": " ".join(str(v) for v in face["bbox"]),
        })
        folder_counts[folder_name] = folder_counts.get(folder_name, 0) + 1

    for path in no_face:
        rows.append({"image": str(path), "group": "_NoFace", "bbox": ""})
        folder_counts["_NoFace"] = folder_counts.get("_NoFace", 0) + 1

    if args.link != "none":
        log(f"Writing groups into {out_dir} as {args.link}s...")
        # One link per (folder, image) pair - a group photo appears in each
        # person's folder exactly once.
        seen: set[tuple[str, str]] = set()
        for row in rows:
            pair = (row["group"], row["image"])
            if pair in seen:
                continue
            seen.add(pair)
            folder = out_dir / row["group"]
            folder.mkdir(exist_ok=True)
            src = Path(row["image"])
            used = place(src, unique_dest(folder, src.name), args.link)
            placements[used] = placements.get(used, 0) + 1

    csv_path = out_dir / "groups.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["image", "group", "bbox"])
        writer.writeheader()
        writer.writerows(rows)

    total = time.time() - run_start
    print("\n" + "=" * 60)
    log("SUMMARY")
    log(f"Images scanned    : {len(images)} ({scanned} newly embedded)")
    log(f"Faces found       : {len(faces)}")
    log(f"People clusters   : {len(people)}")
    log(f"Elapsed           : {human(total)}")
    if scanned:
        log(f"Throughput        : {scanned / total:.1f} img/s")
    if placements:
        log("Link modes used   : " + ", ".join(
            f"{k}={v}" for k, v in sorted(placements.items())))
    log(f"Manifest          : {csv_path}")
    log("Folder breakdown:")
    for folder, count in sorted(folder_counts.items(),
                                key=lambda kv: (-kv[1], kv[0])):
        log(f"  - {folder}: {count} face(s)")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
