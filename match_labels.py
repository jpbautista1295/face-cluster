#!/usr/bin/env python3
"""Name unnamed face clusters from the user's own labelled folders.

Reference identities are discovered automatically: any subfolder of a
reference root whose name is not a Cluster_N / No_Face / underscore
bucket is treated as a label, and folders sharing a name across roots
are merged into one identity.

Every photo is read, never written. Renames happen only with --apply.
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import pickle
import sys
import time

EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
# Bucket names that are not a person's name. "person_" matters because
# unnamed clusters may be promoted to a reference root's top level, and
# must not then be mistaken for an identity called "Person_000".
NOT_A_LABEL = ("cluster_", "no_face", "noface", "person_", "_", ".")


def log(m: str) -> None:
    print(m, flush=True)


def is_label(name: str) -> bool:
    low = name.lower()
    return not any(low.startswith(p) for p in NOT_A_LABEL)


def build_app(det_size: int):
    import onnxruntime as ort
    ort.set_default_logger_severity(3)
    from insightface.app import FaceAnalysis
    app = FaceAnalysis(name="buffalo_l",
                       allowed_modules=["detection", "recognition"],
                       providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(det_size, det_size))
    return app


def iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    aa = (a[2] - a[0]) * (a[3] - a[1])
    bb = (b[2] - b[0]) * (b[3] - b[1])
    return inter / float(aa + bb - inter)


class Embedder:
    """Face embeddings with an on-disk cache keyed by file identity."""

    def __init__(self, cache_path: pathlib.Path, det_size: int):
        self.path = cache_path
        self.det = det_size
        self.app = None
        self.cache: dict = {}
        if cache_path.exists():
            try:
                with cache_path.open("rb") as fh:
                    self.cache = pickle.load(fh) or {}
            except Exception:
                self.cache = {}
        self.hits = self.misses = 0

    def faces(self, p: pathlib.Path):
        """-> list of (embedding, bbox) for one image."""
        import numpy as np
        try:
            st = p.stat()
        except OSError:
            return []
        key = (str(p), int(st.st_mtime), st.st_size, self.det)
        hit = self.cache.get(str(p))
        if hit and hit["key"] == key:
            self.hits += 1
            return hit["faces"]

        if self.app is None:
            self.app = build_app(self.det)
        import cv2
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        out = []
        if img is not None:
            for f in self.app.get(img):
                out.append((np.asarray(f.normed_embedding, dtype=np.float32),
                            tuple(int(v) for v in f.bbox.astype(int))))
        self.cache[str(p)] = {"key": key, "faces": out}
        self.misses += 1
        return out

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        pickle.dump(self.cache, tmp.open("wb"), protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(self.path)


def main() -> int:
    import numpy as np

    ap = argparse.ArgumentParser()
    ap.add_argument("target", type=pathlib.Path)
    ap.add_argument("--refs", type=pathlib.Path, nargs="+", required=True)
    ap.add_argument("--cache", type=pathlib.Path,
                    default=pathlib.Path("/opt/face-cluster/cache/refs.cache"))
    ap.add_argument("--threshold", type=float, default=0.45)
    ap.add_argument("--min-vote", type=float, default=0.60)
    ap.add_argument("--det-size", type=int, default=320)
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    base = args.target.resolve()
    emb = Embedder(args.cache, args.det_size)
    t0 = time.time()

    # ---- discover and build reference identities -------------------------
    folders: dict[str, list[pathlib.Path]] = {}
    for root in args.refs:
        root = root.resolve()
        if not root.is_dir():
            log(f"WARN: missing reference root {root}")
            continue
        for d in sorted(root.iterdir()):
            if d.is_dir() and is_label(d.name):
                folders.setdefault(d.name, []).append(d)

    log(f"discovered {len(folders)} label(s) across {len(args.refs)} folder(s)")
    refs: dict[str, np.ndarray] = {}
    for name, dirs in sorted(folders.items()):
        embs = []
        for d in dirs:
            for f in sorted(d.iterdir()):
                if f.suffix.lower() not in EXT:
                    continue
                got = emb.faces(f)
                if not got:
                    continue
                # The subject of a labelled photo is its most prominent face.
                e, _ = max(got, key=lambda t: (t[1][2]-t[1][0])*(t[1][3]-t[1][1]))
                embs.append(e)
        if embs:
            refs[name] = np.vstack(embs)
    emb.save()
    log(f"built {len(refs)} identity model(s) from "
        f"{sum(len(v) for v in refs.values())} face(s) "
        f"in {time.time()-t0:.0f}s (cache {emb.hits} hit / {emb.misses} miss)")

    # ---- gather the clusters to test ------------------------------------
    manifest = base / "groups.csv"
    with manifest.open() as fh:
        rows = list(csv.DictReader(fh))
    by_group: dict[str, list[tuple[str, tuple]]] = {}
    for r in rows:
        if not r["bbox"] or r["group"].startswith("_"):
            continue
        box = tuple(int(v) for v in r["bbox"].split())
        by_group.setdefault(r["group"], []).append(
            (pathlib.Path(r["image"]).name, box))

    def classify(group: str):
        embs = []
        for fname, box in by_group[group]:
            p = base / group / fname
            if not p.exists():
                continue
            got = emb.faces(p)
            if not got:
                continue
            # Pick the face this manifest row refers to, not a bystander.
            e, _ = max(got, key=lambda t: iou(t[1], box))
            embs.append(e)
        if not embs:
            return None
        E = np.vstack(embs)
        votes, dists = [], []
        for e in E:
            scored = sorted((float(np.min(1.0 - R @ e)), n) for n, R in refs.items())
            d, n = scored[0]
            dists.append((d, n))
            votes.append(n if d <= args.threshold else None)
        tally: dict[str, int] = {}
        for v in votes:
            if v:
                tally[v] = tally.get(v, 0) + 1
        name, cnt = (max(tally.items(), key=lambda kv: kv[1]) if tally else (None, 0))
        return {"n": len(E), "closest": min(dists), "name": name,
                "votes": cnt, "share": cnt / len(E)}

    # Controls first: folders already named tell us whether this works.
    controls = [g for g in sorted(by_group) if not g.startswith("Person_")]
    unnamed = [g for g in sorted(by_group) if g.startswith("Person_")]

    if controls:
        log("\n--- control: folders already named (expect agreement) ---")
        for g in controls:
            r = classify(g)
            if not r:
                continue
            flag = "OK" if r["name"] == g else ("expected " + g)
            log(f"{g:16s} {r['n']:3d} face(s) | best {r['name'] or '-':18s} "
                f"{r['share']:4.0%} | closest d={r['closest'][0]:.3f} -> {flag}")

    log("\n--- unnamed clusters ---")
    proposals = {}
    for g in unnamed:
        r = classify(g)
        if not r:
            log(f"{g:16s} no faces recovered")
            continue
        ok = r["name"] and r["share"] >= args.min_vote
        log(f"{g:16s} {r['n']:3d} face(s) | best {r['name'] or '-':18s} "
            f"{r['votes']}/{r['n']} ({r['share']:.0%}) | closest "
            f"{r['closest'][1]} d={r['closest'][0]:.3f} -> "
            f"{'MATCH' if ok else 'no match'}")
        if ok:
            proposals[g] = r["name"]
    emb.save()

    if not proposals:
        log("\nNothing met the threshold; no renames proposed.")
        return 0

    log("\nproposed renames:")
    for g, n in proposals.items():
        collide = " (COLLIDES with existing folder)" if (base / n).exists() else ""
        log(f"  {g} -> {n}{collide}")

    if not args.apply:
        log("\n(dry run - pass --apply to rename)")
        return 0

    applied = {}
    for g, n in proposals.items():
        src, dest = base / g, base / n
        if dest.exists():
            log(f"SKIP {g} -> {n}: destination exists, merge left to you")
            continue
        src.rename(dest)
        applied[g] = n
        log(f"renamed {g} -> {n}")
    if applied:
        for r in rows:
            if r["group"] in applied:
                r["group"] = applied[r["group"]]
        with manifest.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["image", "group", "bbox"])
            w.writeheader()
            w.writerows(rows)
        log(f"groups.csv updated ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
