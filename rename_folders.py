#!/usr/bin/env python3
"""Rename cluster folders, keeping groups.csv in step.

Replaces the one-off rename scripts: names are passed on the command
line rather than baked in, so no personal data lives in this file.

    rename_folders.py <dir> Person_003="Firstname Lastname" Person_007=Nickname

Any groups.csv in <dir> is rewritten so its group column keeps matching
the folder names on disk. A rename whose destination already exists is
skipped rather than merged, since merging two people's folders is a
judgement call this script should not make on its own.
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import sys


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("directory", type=pathlib.Path,
                    help="folder containing the cluster folders")
    ap.add_argument("renames", nargs="+", metavar="OLD=NEW",
                    help="one or more folder renames")
    ap.add_argument("--dry-run", action="store_true",
                    help="report what would change and exit")
    args = ap.parse_args()

    base = args.directory.expanduser().resolve()
    if not base.is_dir():
        print(f"ERROR: not a directory: {base}")
        return 2

    pairs = []
    for spec in args.renames:
        if "=" not in spec:
            print(f"ERROR: expected OLD=NEW, got {spec!r}")
            return 2
        old, new = spec.split("=", 1)
        old, new = old.strip(), new.strip()
        if not old or not new:
            print(f"ERROR: empty name in {spec!r}")
            return 2
        pairs.append((old, new))

    applied: dict[str, str] = {}
    for old, new in pairs:
        src, dest = base / old, base / new
        if not src.is_dir():
            print(f"SKIP {old}: not present")
            continue
        if dest.exists():
            print(f"SKIP {old} -> {new}: destination exists (merge not automatic)")
            continue
        if args.dry_run:
            print(f"would rename  {old}  ->  {new}")
            applied[old] = new
            continue
        src.rename(dest)
        applied[old] = new
        print(f"renamed  {old}  ->  {new}")

    manifest = base / "groups.csv"
    if applied and manifest.exists() and not args.dry_run:
        with manifest.open() as fh:
            rows = list(csv.DictReader(fh))
        changed = sum(1 for r in rows if r["group"] in applied)
        for r in rows:
            if r["group"] in applied:
                r["group"] = applied[r["group"]]
        with manifest.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["image", "group", "bbox"])
            w.writeheader()
            w.writerows(rows)
        print(f"groups.csv updated ({changed} of {len(rows)} rows)")
    elif applied and not manifest.exists():
        print("note: no groups.csv here, folders renamed only")

    if args.dry_run:
        print("\n(dry run - nothing changed)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
