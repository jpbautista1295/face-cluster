#!/usr/bin/env python3
"""Move the person folders up one level, then remove the loose duplicates.

Every loose image at the top level is a hardlink to the same data as its
copy inside a person folder. Removing the top-level name therefore frees
no data as long as at least one other link survives -- so each unlink is
guarded by that check rather than done blindly.
"""

import pathlib
import shutil
import sys

EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MARKER = ".face-cluster-output"


def main(target: str) -> int:
    base = pathlib.Path(target).resolve()
    people = base / "_people"
    if not people.is_dir():
        print(f"ERROR: {people} is not a directory")
        return 2

    # --- 1. move the folders up -------------------------------------------
    moved = []
    for d in sorted(people.iterdir()):
        if not d.is_dir():
            continue
        dest = base / d.name
        if dest.exists():
            print(f"SKIP (name already taken at top level): {d.name}")
            continue
        shutil.move(str(d), str(dest))
        # Re-run guard: the scanner skips any directory holding this marker,
        # and the app hides dotfiles, so it stays invisible when browsing.
        (dest / MARKER).touch()
        moved.append(dest.name)
    print(f"moved {len(moved)} folder(s) up: {', '.join(moved)}")

    manifest = people / "groups.csv"
    if manifest.exists():
        shutil.move(str(manifest), str(base / "groups.csv"))
        print("kept manifest at groups.csv")

    leftovers = [p.name for p in people.iterdir() if p.name != MARKER]
    if leftovers:
        print(f"NOT removing _people, unexpected leftovers: {leftovers}")
    else:
        shutil.rmtree(people)
        print("_people wrapper removed (was empty)")

    # --- 2. index every link that now lives in a subfolder ----------------
    links: dict[int, list[pathlib.Path]] = {}
    for d in base.iterdir():
        if not d.is_dir() or not (d / MARKER).exists():
            continue
        for f in d.iterdir():
            if f.is_file() and f.suffix.lower() in EXT:
                links.setdefault(f.stat().st_ino, []).append(f)

    # --- 3. guarded delete of the loose top-level copies -------------------
    deleted = kept = 0
    for p in sorted(base.iterdir()):
        if not p.is_file() or p.suffix.lower() not in EXT:
            continue
        st = p.stat()
        survivors = [q for q in links.get(st.st_ino, []) if q != p]
        if not survivors:
            print(f"  KEPT (no surviving link, would lose data): {p.name}")
            kept += 1
            continue
        if st.st_nlink < 2:
            print(f"  KEPT (link count {st.st_nlink}, not safe): {p.name}")
            kept += 1
            continue
        p.unlink()
        deleted += 1

    print(f"\ndeleted {deleted} loose duplicate name(s); kept {kept}")
    remaining = [p.name for p in base.iterdir()
                 if p.is_file() and p.suffix.lower() in EXT]
    print(f"loose images left at top level: {len(remaining)}")
    if remaining:
        print("  " + ", ".join(sorted(remaining)[:10]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
