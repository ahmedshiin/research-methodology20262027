"""
Load HaGRIDv2 hand landmarks (annotations only, no images) into numpy arrays.

Expected layout (path given with --root):
    root/
        train/  call.json, dislike.json, ...
        val/    ...
        test/   ...

Output: a single .npz file with, for each split:
    X_<split>      (n, 21, 2)  normalised landmarks
    y_<split>      (n,)        class index
    users_<split>  (n,)        user_id (for subject-wise cross-validation)
and `classes`, the list of gesture names (index -> name).

Usage:
    python load_hagrid.py --root path/to/annotations --max-per-class 2000
"""
import argparse
import json
from pathlib import Path

import numpy as np

WRIST = 0        # MediaPipe landmark 0
MIDDLE_MCP = 9   # base of the middle finger, used as the hand-size reference
SPLITS = ("train", "val", "test")


def normalize(X):
    """Translate so the wrist is at the origin, then scale by wrist->middle-MCP distance.

    Makes features independent of where the hand is in the image and of its
    distance to the camera.
    """
    X = X - X[:, WRIST:WRIST + 1, :]
    scale = np.linalg.norm(X[:, MIDDLE_MCP, :], axis=1)
    scale[scale == 0] = 1.0
    return X / scale[:, None, None]


def load_split(split_dir, classes, max_per_class=None, seed=0):
    """Read every <gesture>.json of one split and return (X, y, users, stats)."""
    rng = np.random.default_rng(seed)
    X, y, users, stats = [], [], [], {}

    for class_idx, gesture in enumerate(classes):
        path = Path(split_dir) / f"{gesture}.json"
        if not path.exists():
            stats[gesture] = (0, 0)
            continue
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)

        samples = []
        for ann in data.values():
            labels = ann.get("labels") or []
            landmarks = ann.get("hand_landmarks") or []
            # labels[i] and hand_landmarks[i] describe the same hand.
            # Keep only the hand doing the target gesture (the other hand,
            # if present, is labelled no_gesture) and only complete skeletons.
            for label, lm in zip(labels, landmarks):
                if label == gesture and lm and len(lm) == 21:
                    samples.append((lm, ann["user_id"]))

        available = len(samples)
        if max_per_class and available > max_per_class:
            keep = rng.choice(available, max_per_class, replace=False)
            samples = [samples[i] for i in keep]

        for lm, uid in samples:
            X.append(lm)
            y.append(class_idx)
            users.append(str(uid))
        stats[gesture] = (available, len(samples))

    X = np.asarray(X, dtype=np.float32).reshape(-1, 21, 2)
    return normalize(X), np.asarray(y, dtype=np.int64), np.asarray(users, dtype=str), stats


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True, help="folder containing train/ val/ test/")
    parser.add_argument("--out", default="hagrid_landmarks.npz")
    parser.add_argument("--max-per-class", type=int, default=None,
                        help="cap per class and per split (e.g. 2000) to keep experiments fast")
    parser.add_argument("--classes", nargs="*", default=None,
                        help="subset of gestures to keep (default: all except no_gesture)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    root = Path(args.root)
    classes = args.classes or sorted(p.stem for p in (root / "train").glob("*.json")
                                     if p.stem != "no_gesture")

    arrays = {"classes": np.asarray(classes)}
    for split in SPLITS:
        if not (root / split).exists():
            print(f"[{split}] folder not found, skipped")
            continue
        X, y, users, stats = load_split(root / split, classes, args.max_per_class, args.seed)
        arrays[f"X_{split}"], arrays[f"y_{split}"], arrays[f"users_{split}"] = X, y, users
        print(f"\n[{split}] {len(X)} hands, {len(set(users))} users")
        for g, (avail, kept) in stats.items():
            print(f"  {g:<18} available={avail:<7} kept={kept}")

    np.savez_compressed(args.out, **arrays)
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
