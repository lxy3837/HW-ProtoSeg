# 投稿后探索，未包含在已投稿论文中 / POST-SUBMISSION RESEARCH, NOT IN SUBMITTED PAPER
"""Create retained input PNGs and indexed masks from authorized BraTS 2021 NIfTI volumes."""
import argparse
from collections import defaultdict
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image
from split_manifest import read_slices


def normalize(image):
    values = image.get_fdata()
    clipped = np.clip(values, *np.percentile(values, (1, 99)))
    return (clipped - clipped.min()) / (clipped.max() - clipped.min() + 1e-8)


def prepare(raw, manifest, output):
    cases = defaultdict(list)
    for patient, z in read_slices(manifest):
        cases[patient].append(z)
    for patient, slices in cases.items():
        volumes = [nib.load(raw / patient / f"{patient}_{suffix}.nii.gz")
                   for suffix in ("t1ce", "t2", "flair", "seg")]
        reference = volumes[-1]
        if len(reference.shape) != 3 or reference.shape[:2] != (240, 240) or any(
            image.shape != reference.shape or not np.allclose(image.affine, reference.affine, atol=1e-4)
            for image in volumes[:3]
        ):
            raise ValueError(f"Unexpected image geometry for {patient}")
        channels = [normalize(image) for image in volumes[:3]]
        labels = np.asanyarray(reference.dataobj)
        if not np.isin(labels, [0, 1, 2, 4]).all():
            raise ValueError(f"Unexpected native labels for {patient}")
        masks = np.where(labels == 4, 3, labels).astype(np.uint8)
        for group in ("images", "labels"):
            (output / group / patient).mkdir(parents=True, exist_ok=True)
        for z in slices:
            if z < 0 or z >= reference.shape[2]:
                raise ValueError(f"Invalid axial index for {patient}: {z}")
            rgb = (255 * np.stack([ch[:, :, z] for ch in channels], axis=-1)).astype(np.uint8)
            Image.fromarray(rgb).save(output / "images" / patient / f"{z:03d}.png")
            Image.fromarray(masks[:, :, z]).save(output / "labels" / patient / f"{z:03d}.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "manifest", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    prepare(args.raw, args.manifest, args.output)
