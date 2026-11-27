# 投稿后探索，未包含在已投稿论文中 / POST-SUBMISSION RESEARCH, NOT IN SUBMITTED PAPER
"""Read the public BraTS 2021 retained-slice manifests."""
import csv
import re


def read_slices(manifest):
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["patient", "axial_index"]:
            raise ValueError("Expected patient and axial_index columns")
        slices = set()
        for row in reader:
            patient = row["patient"]
            if not patient or not re.fullmatch(r"BraTS2021_[0-9]{5}", patient):
                raise ValueError("Expected a public BraTS 2021 case identifier")
            index = int(row["axial_index"])
            if index < 0 or (patient, index) in slices:
                raise ValueError("Expected unique, zero-based slice indices")
            slices.add((patient, index))
    if not slices:
        raise ValueError("Expected at least one slice")
    return sorted(slices)
