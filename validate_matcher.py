#!/usr/bin/env python3
"""Positive control for the label matcher.

For each hand-named folder, measure how far its own faces sit from the
REST of its own folder (leave-one-out), versus from the other identities.
If same-person distances are well below the 0.45 threshold and
different-person distances well above it, a "no match" verdict from
match_labels.py is trustworthy rather than a bug.
"""

import pathlib
import sys

import numpy as np

EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def main() -> int:
    refbase = pathlib.Path(sys.argv[1]).resolve()
    names = sys.argv[2:]

    import onnxruntime as ort
    ort.set_default_logger_severity(3)
    import cv2
    from insightface.app import FaceAnalysis
    app = FaceAnalysis(name="buffalo_l",
                       allowed_modules=["detection", "recognition"],
                       providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(320, 320))

    ids = {}
    for name in names:
        embs = []
        for f in sorted((refbase / name).iterdir()):
            if f.suffix.lower() not in EXT:
                continue
            img = cv2.imread(str(f), cv2.IMREAD_COLOR)
            if img is None:
                continue
            got = app.get(img)
            if not got:
                continue
            best = max(got, key=lambda fa: (fa.bbox[2]-fa.bbox[0])*(fa.bbox[3]-fa.bbox[1]))
            embs.append(np.asarray(best.normed_embedding, dtype=np.float32))
        ids[name] = np.vstack(embs)

    print(f"\n{'identity':16s} {'n':>3s}  {'self (leave-one-out)':>22s}  {'nearest other':>26s}")
    print("-" * 74)
    ok = True
    for name, E in ids.items():
        self_d = []
        for i in range(len(E)):
            others = np.delete(E, i, axis=0)
            if len(others) == 0:
                continue
            self_d.append(float(np.min(1.0 - others @ E[i])))
        cross = []
        for other, R in ids.items():
            if other == name:
                continue
            cross.append((float(np.min(1.0 - R @ E.T)), other))
        best_cross = min(cross) if cross else (float("nan"), "-")
        med = float(np.median(self_d)) if self_d else float("nan")
        print(f"{name:16s} {len(E):3d}  median d={med:.3f}          "
              f"{best_cross[1]} d={best_cross[0]:.3f}")
        if not (med < 0.45 < best_cross[0]):
            ok = False

    print("-" * 74)
    print("Same-person distances below 0.45 and different-person above it: "
          f"{'YES - matcher is sound' if ok else 'NO - matcher unreliable'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
