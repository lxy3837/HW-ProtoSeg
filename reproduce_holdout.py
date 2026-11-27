# 投稿后探索，未包含在已投稿论文中 / POST-SUBMISSION RESEARCH, NOT IN SUBMITTED PAPER
"""Recompute the primary three-seed holdout table and its paired uncertainty."""
import csv
from pathlib import Path

import numpy as np


def summarize(path):
    seeds = (42, 123, 777)
    regions = ("WT", "TC", "ET")
    values = np.full((250, len(seeds), len(regions), 2), np.nan)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            patient = int(row["patient_index"])
            if not 0 <= patient < len(values):
                raise ValueError("Unexpected patient index")
            cell = values[patient, seeds.index(int(row["seed"])), regions.index(row["region"])]
            if not np.isnan(cell).all():
                raise ValueError("Duplicate patient, seed and region")
            cell[:] = float(row["prototype_dice"]), float(row["uper140_dice"])
    if not np.isfinite(values).all():
        raise ValueError("Missing measurements")
    for seed, means in zip(seeds, values.mean(axis=(0, 2)) * 100):
        print(f"Seed {seed}: prototype {means[0]:.3f}%, UPerNet-140 {means[1]:.3f}%")
    print("Three-seed means (%):", values.mean(axis=(0, 1, 2)) * 100)
    difference = (values[..., 0] - values[..., 1]).mean(axis=(1, 2))
    delta = difference.mean()
    indices = np.random.default_rng(20261124).integers(0, len(values), (5000, len(values)))
    interval = np.quantile(difference[indices].mean(axis=1), (0.025, 0.975))
    rng = np.random.default_rng(20261127)
    extreme = 0
    for _ in range(100):
        signs = 2 * rng.integers(0, 2, (1000, len(values)), dtype=np.int8) - 1
        extreme += np.count_nonzero(np.abs((difference * signs).mean(axis=1)) >= abs(delta))
    print("Difference and paired 95% interval (pp):", delta * 100, interval * 100)
    print("Two-sided paired sign-flip p:", (extreme + 1) / 100001)


if __name__ == "__main__":
    summarize(Path(__file__).with_name("patient_region_metrics.csv"))
