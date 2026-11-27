# 投稿后探索，未包含在已投稿论文中 / POST-SUBMISSION RESEARCH, NOT IN SUBMITTED PAPER
"""Evaluate one exported checkpoint on the retained slices listed in one manifest."""
import argparse
from itertools import groupby
from pathlib import Path

import cv2
import numpy as np
from infer import load_model, predict
from split_manifest import read_slices

REGIONS = {"WT": [1, 2, 3], "TC": [1, 3], "ET": [3]}


def score(confusion, labels):
    overlap = confusion[np.ix_(labels, labels)].sum()
    size = confusion[labels, :].sum() + confusion[:, labels].sum()
    return 2 * overlap / size if size else 1.0


def evaluate(model, manifest, root):
    rows = read_slices(manifest)
    scores = []
    for patient, group in groupby(rows, key=lambda pair: pair[0]):
        confusion = np.zeros((4, 4), dtype=np.int64)
        for _, z in group:
            relative = Path(patient) / f"{z:03d}.png"
            prediction = predict(model, root / "images" / relative)
            truth = cv2.imread(str(root / "labels" / relative), cv2.IMREAD_UNCHANGED)
            if truth is None or truth.shape != (240, 240) or not np.isin(truth, [0, 1, 2, 3]).all():
                raise ValueError(f"Expected a 240 x 240 indexed reference mask at {relative}")
            counts = np.bincount((4 * truth.astype(np.int64) + prediction).ravel(), minlength=16)
            confusion += counts.reshape(4, 4)
        scores.append([score(confusion, labels) for labels in REGIONS.values()])
    means = 100 * np.mean(scores, axis=0)
    return dict(patients=len(scores), retained_slices=len(rows), **dict(zip(REGIONS, means)), macro_Dice_pct=means.mean())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("weights", "manifest", "root"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    print(evaluate(load_model(args.weights), args.manifest, args.root))
