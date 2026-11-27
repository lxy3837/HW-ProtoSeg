# 投稿后探索，未包含在已投稿论文中 / POST-SUBMISSION RESEARCH, NOT IN SUBMITTED PAPER
"""Run a frozen 2D BraTS decoder on one stored axial PNG."""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)


def load_model(path):
    return torch.jit.load(str(path), map_location="cpu").eval()


@torch.inference_mode()
def predict(model, path):
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None or image.dtype != np.uint8 or image.shape != (240, 240, 3):
        raise ValueError(f"Expected a 240 x 240 8-bit three-channel PNG at {path}")
    pixels = cv2.resize(image, (224, 224), interpolation=cv2.INTER_LINEAR)
    tensor = torch.from_numpy((pixels.astype(np.float32) - MEAN) / STD)
    logits = model(tensor.permute(2, 0, 1).contiguous().unsqueeze(0))
    if logits.shape != (1, 4, 240, 240):
        raise ValueError(f"Unexpected output shape: {logits.shape}")
    return logits.argmax(1)[0].numpy().astype(np.uint8)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("weights", "input", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.output.suffix.lower() != ".png" or args.input.resolve() == args.output.resolve():
        parser.error("Choose a distinct output PNG.")
    mask = predict(load_model(args.weights), args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), mask):
        raise OSError(f"Cannot write {args.output}")
