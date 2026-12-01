# face-cluster

Group a folder of photos by the people in them, then name those groups
from folders you have already labelled yourself.

Written to replace a DeepFace/TensorFlow script that took about an hour
per folder and produced unreliable groups. On the same hardware and the
same 143 photos, this does it in **18 seconds** — and finds more faces.

## Why it is faster

The original was slow for two reasons, neither of them the images:

- DeepFace's Keras `retinaface` detector plus `Facenet512` carries very
  heavy per-image overhead.
- It ran 6 worker processes, each letting TensorFlow use every core, so
  roughly 48 threads contended over 8 logical cores. That thrashing was
  the single biggest cost.

This uses InsightFace `buffalo_l` on ONNX Runtime in one process with
one model load. A GPU is supported (`--gpu`) but unnecessary for normal
photo sizes; CPU runs at about 8 images/second.

`--det-size 320` is the default rather than 640: on small photos it
measured both faster *and* slightly higher recall, with 9 of 11 person
groups identical and the other two differing by one photo each.

## Why its groups are better

The original called `DeepFace.represent(...)` and kept `objs[0]` — the
first detected face only. In a group photo everyone else was discarded,
and a photo could be filed under a bystander rather than its subject.

Measured consequence on real folders: one cluster the old script called
a single person turned out to hold **15 different people**, another
held 3.

This keeps every face in every photo, so a group shot is filed under
each person in it.

## Safety

Nothing is moved or deleted during clustering. Groups are emitted as
hardlinks into a separate output directory, so a group photo can sit in
several people's folders at no extra disk cost, and discarding a result
means deleting one folder.

`flatten.py` does delete the loose originals once groups exist, but only
after confirming per file that the inode still has another link and
`st_nlink >= 2`. Removing a hardlink frees no data while another name
for it survives.

## Scripts

| Script | Purpose |
|---|---|
| `group_faces.py` | Detect, embed and cluster faces; write groups + `groups.csv` |
| `match_labels.py` | Name unnamed clusters from your own labelled folders |
| `validate_matcher.py` | Leave-one-out control: proves matching works before you trust a "no match" |
| `check_split.py` | Compare clusters pairwise to catch an over-split |
| `flatten.py` | Move groups up a level and remove the loose duplicates (guarded) |
| `promote.py` | Lift a cluster folder's groups into its parent directory |
| `rename_folders.py` | Rename folders, keeping `groups.csv` in step |

## Tests

Stdlib `unittest` only -- no model download, no GPU, and none of the
heavy dependencies needed:

```sh
python3 -m unittest discover -s tests
```

59 tests. The emphasis is on `flatten.py`, the one script that deletes
photos: its tests assert that a loose original is removed only when
another hardlink to the same inode survives, and that a file with no
surviving link is kept even though that leaves the layout untidy.

## Install

Needs Python 3.9+. On a PEP-668 distribution (Debian 12/13 and similar)
a virtualenv is required.

```sh
python3 -m venv venv
./venv/bin/pip install numpy onnxruntime scikit-learn opencv-python-headless insightface
```

The `buffalo_l` model pack (~280 MB) downloads automatically on first
run and is cached in `~/.insightface/`.

## Usage

Cluster a folder. Originals are untouched:

```sh
./venv/bin/python group_faces.py /path/to/photos --out /path/to/photos/_people
```

Retune the grouping. Embeddings are cached, so this costs about a
second rather than a full rescan:

```sh
./venv/bin/python group_faces.py /path/to/photos --out ... --eps 0.50
```

`--eps` is the DBSCAN cosine-distance threshold. Lower is stricter and
yields more, smaller groups. For reference, on one real collection
genuine same-person pairs measured 0.17–0.32 and different people
0.68–0.83, so the 0.42 default sits in the gap.

Name clusters from folders you labelled yourself. Reference folders are
discovered automatically — any subfolder that is not a `Cluster_N`,
`No_Face*`, `Person_*` or underscore bucket counts as a label, and
folders sharing a name across roots merge into one identity:

```sh
./venv/bin/python match_labels.py /path/to/photos/_people \
    --refs /path/to/labelled-collection-a /path/to/labelled-collection-b
```

That prints distances and a proposed rename per cluster and changes
nothing. Add `--apply` once the proposal looks right. It also
re-classifies any already-named folder as a built-in control, so you
can see the method agreeing with known answers in the same output.

Before trusting a "no match", confirm the matcher can recognise known
people at all:

```sh
./venv/bin/python validate_matcher.py /path/to/labelled-collection "Name One" "Name Two"
```

Then commit the layout, and optionally lift it into the parent folder:

```sh
./venv/bin/python flatten.py /path/to/photos
./venv/bin/python promote.py /path/to/photos/Cluster_2
```

## Notes

- A folder's file count can be lower than its face count. Scanned
  magazine pages often hold several shots of one person, and only one
  hardlink is written per folder-and-image pair.
- `groups.csv` records `image,group,bbox`. The bounding box is what lets
  `match_labels.py` pick the right face in a photo containing several
  people instead of guessing.
- Folders named `Person_*` are deliberately excluded from label
  discovery, so promoting an unnamed cluster into a reference directory
  cannot invent an identity called "Person_000".
