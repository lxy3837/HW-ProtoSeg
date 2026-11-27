# HW-ProtoSeg inference and evaluation

投稿后探索，未包含在已投稿论文中 / POST-SUBMISSION RESEARCH, NOT IN SUBMITTED PAPER

This package accompanies the revision. It contains the frozen seed-42 inference entry points for the 2D prototype and parameter-matched UPerNet-140 comparison, patient-disjoint BraTS 2021 manifests and patient-level measurements from the three-seed holdout experiment.

## Installation

Use a Python environment with PyTorch, NumPy, OpenCV, NiBabel and Pillow. For example, run `python -m pip install torch numpy opencv-python-headless nibabel pillow`.

## Recompute the main table

Run `python reproduce_holdout.py` with NumPy installed. It reads `patient_region_metrics.csv`, pairs the two models within each patient, averages across three seeds and three regions, then resamples patients. The reported difference is −0.051 percentage points (95% bootstrap interval −0.242 to +0.123). The two-sided paired sign-flip test gives p = 0.595. Each row contains a within-release patient index, region and seed.

## Run a checkpoint

The companion model folder contains `prototype_s42.pt` and `uper140_s42.pt`. Place the exported files in a local directory named `models` for the examples below. The models were exported with PyTorch 2.7.1. The inference script uses PyTorch, OpenCV and NumPy. Preparing PNGs from raw volumes also needs NiBabel and Pillow.

```sh
python prepare_slices.py --raw /path/to/BraTS2021 --manifest splits/test.csv --output prepared
python infer.py --weights models/prototype_s42.pt --input prepared/images/BraTS2021_00005/072.png --output prediction.png
python evaluate.py --weights models/prototype_s42.pt --manifest splits/test.csv --root prepared
python evaluate.py --weights models/uper140_s42.pt --manifest splits/test.csv --root prepared
```

Use the original licensed BraTS 2021 training cases, with files at `<raw>/<patient>/<patient>_{t1ce,t2,flair,seg}.nii.gz`. Each modality is clipped at its volume-level 1st and 99th percentiles and scaled to 8-bit. The stored RGB channels are T1ce, T2 and FLAIR. The inference reader uses OpenCV's BGR order, resizes to 224 × 224 and applies the frozen channel normalization. The exported models return four logits on the original 240 × 240 grid. Output mask values are 0 (background), 1 (necrotic/non-enhancing core), 2 (edema) and 3 (enhancing tumor). Preparation remaps the native BraTS enhancing-tumor label 4 to 3.

## Evaluation scope

The train, development and internal holdout manifests contain 876, 125 and 250 patients, respectively. The axial indices are zero-based. Each manifest selects the retained tumor-containing slices. For each patient, the scorer pools pixel counts over these slices and computes Dice for whole tumor, tumor core and enhancing tumor. A double-empty region scores 1. Patients and regions receive equal weight. Expected seed-42 holdout macro Dice is 84.892% for the prototype decoder and 84.768% for UPerNet-140. Export checks use a reference slice; complete-cohort results and the three-seed measurements come from the frozen native evaluation.

`prototype_3d.py` contains the shared-prototype decoder used in the separately trained volumetric extension. The exported weight files both implement the 2D experiment. The manifests and derived metrics accompany the code; MRI volumes come from the authorized BraTS distribution.
