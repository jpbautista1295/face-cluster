#!/usr/bin/env python3
"""Promote a cluster folder's person folders to its parent directory.

Used to lift the groups found inside a Cluster_N folder up so they sit
beside the hand-named folders. Moves are within one filesystem, so
inodes and hardlinks survive untouched.

The emptied wrapper is removed only once nothing but the manifest and
our own marker is left in it.
"""

import pathlib
import shutil
import sys

MARKER = ".face-cluster-output"
EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def main(wrapper: str) -> int:
    src_dir = pathlib.Path(wrapper).resolve()
    parent = src_dir.parent

    # Record inodes up front so we can prove nothing was lost.
    before = {p.stat().st_ino for p in src_dir.rglob("*")
              if p.is_file() and p.suffix.lower() in EXT}

    moved = []
    for d in sorted(src_dir.iterdir()):
        if not d.is_dir():
            continue
        dest = parent / d.name
        if dest.exists():
            print(f"SKIP {d.name}: already exists in {parent.name}")
            continue
        shutil.move(str(d), str(dest))
        moved.append(dest)
        print(f"moved  {d.name}  ->  {parent.name}/{d.name}")

    manifest = src_dir / "groups.csv"
    if manifest.exists():
        dest = parent / "groups.csv"
        if dest.exists():
            print(f"left manifest in place: {parent.name}/groups.csv already exists")
        else:
            shutil.move(str(manifest), str(dest))
            print(f"moved  groups.csv  ->  {parent.name}/groups.csv")

    leftover = [p.name for p in src_dir.iterdir() if p.name != MARKER]
    if leftover:
        print(f"KEPT {src_dir.name}, still holds: {leftover}")
    else:
        shutil.rmtree(src_dir)
        print(f"removed empty wrapper {src_dir.name}")

    after = set()
    for d in moved:
        after |= {p.stat().st_ino for p in d.rglob("*")
                  if p.is_file() and p.suffix.lower() in EXT}
    print(f"\ninodes before: {len(before)}  after: {len(after)}  "
          f"lost: {len(before - after)}")
    return 0 if before == after else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
