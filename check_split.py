#!/usr/bin/env python3
"""Check whether any two clusters are really the same person.

Fragmentation would show up as a pair of clusters whose faces sit within
same-person range of each other. Reports every pair closer than a cutoff
so an over-split can be spotted before folders are committed.
"""

import csv
import pathlib
import pickle
import sys

import numpy as np

EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def main() -> int:
    base = pathlib.Path(sys.argv[1]).resolve()
    with open(sys.argv[2], "rb") as fh:
        cache = pickle.load(fh)
    cutoff = float(sys.argv[3]) if len(sys.argv) > 3 else 0.55

    groups: dict[str, list[np.ndarray]] = {}
    with (base / "groups.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        if r["group"].startswith("_") or not r["bbox"]:
            continue
        # The scan cached faces under the ORIGINAL top-level path.
        entry = cache.get(str(base.parent / pathlib.Path(r["image"]).name))
        if not entry:
            entry = cache.get(r["image"])
        if not entry or not entry["faces"]:
            continue
        box = tuple(int(v) for v in r["bbox"].split())

        def iou(b):
            ix1, iy1 = max(b[0], box[0]), max(b[1], box[1])
            ix2, iy2 = min(b[2], box[2]), min(b[3], box[3])
            iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
            if iw * ih == 0:
                return 0.0
            aa = (b[2] - b[0]) * (b[3] - b[1])
            bb = (box[2] - box[0]) * (box[3] - box[1])
            return iw * ih / float(aa + bb - iw * ih)

        emb, _ = max(entry["faces"], key=lambda t: iou(t[1]))
        groups.setdefault(r["group"], []).append(emb)

    names = sorted(groups)
    mats = {n: np.vstack(groups[n]) for n in names}
    print(f"{len(names)} cluster(s) compared pairwise "
          f"(flagging anything closer than {cutoff})\n")

    flagged = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            d = float((1.0 - mats[a] @ mats[b].T).min())
            if d < cutoff:
                flagged.append((d, a, b))

    if not flagged:
        print("No pair is within same-person range.")
        print("=> the split into separate folders is sound, not an over-split.")
    else:
        print("Pairs close enough to possibly be one person:")
        for d, a, b in sorted(flagged):
            print(f"  {a} <-> {b}  min d={d:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
