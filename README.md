# Brain MRI Super-Resolution + Tumor Segmentation

A two-stage deep-learning pipeline for the BraTS 2019 brain-tumor dataset. A
fine-tuned **ESRGAN** super-resolves low-resolution MRI slices, and an **FPN
(ResNet-50)** model segments tumor sub-regions from the enhanced images. The
repository also includes comparisons against classical interpolation
(bicubic / bilinear / lanczos) and pretrained segmentation baselines (U-Net,
DeepLabV3).

## Pipeline

```
3D NIfTI volumes
      │  z-score normalize, slice to 2D, drop empty slices
      ▼
HR slices ──(×4 bicubic downscale)──▶ LR slices
      │
      ▼
ESRGAN fine-tune (MSE + MAE + VGG19 perceptual + L2)
      │  best model → models/esrgan_finetuned/
      ▼
Super-resolved slices ──▶ FPN segmentation (Dice loss, 4 classes)
      │
      ▼
Tumor masks: Background · Tumor Core · Edema · Enhancing Tumor
```

## Repository layout

```
.
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── models/
│   └── esrgan_finetuned/        # trained ESRGAN SavedModel (committed)
│       ├── saved_model.pb
│       ├── fingerprint.pb
│       └── variables/
├── notebooks/
│   └── data-processing-esrgan-finetuning-segmentation.ipynb  # original end-to-end notebook
└── src/
    ├── config.py               # all paths & hyperparameters
    ├── data_preparation.py     # step 1: NIfTI → normalized 2D .npy slices
    ├── lr_hr_pairs.py          # step 2: build & load LR/HR pairs (RGB)
    ├── esrgan_finetune.py      # step 3: fine-tune ESRGAN-tf2
    ├── esrgan_inference.py     # step 4: SR inference + PSNR/SSIM
    ├── segmentation.py         # step 5: FPN segmentation training
    └── visualization.py        # optional plotting / comparison helpers
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # optional
pip install -r requirements.txt
```

## Data

This project uses the **BraTS 2019** training data (not included — it requires
registration). Download it and point `INPUT_DIR` in `src/config.py` (or the
`INPUT_DIR` environment variable) at the `HGG/` folder, e.g.:

```
data/raw/MICCAI_BraTS_2019_Data_Training/HGG/
```

All paths are centralized in `src/config.py`; the original notebook used
Kaggle `/kaggle/...` paths, which have been replaced with configurable
`data/` paths here.

## Usage

Run the stages in order (each reads/writes under `data/working/`):

```bash
python -m src.data_preparation     # 1. NIfTI volumes → 2D slices
python -m src.lr_hr_pairs          # 2. generate LR/HR pairs
python -m src.esrgan_finetune      # 3. fine-tune ESRGAN (writes models/esrgan_finetuned/)
python -m src.esrgan_inference     # 4. super-resolve + report PSNR/SSIM
python -m src.segmentation         # 5. train FPN segmentation model
```

To use the shipped model instead of retraining, skip step 3 —
`src.esrgan_inference.load_model()` loads `models/esrgan_finetuned/` by default.

## Model

`models/esrgan_finetuned/` is a TensorFlow SavedModel fine-tuned from
[`captain-pool/esrgan-tf2`](https://tfhub.dev/captain-pool/esrgan-tf2/1) on
brain-MRI slices. Load it with:

```python
import tensorflow as tf
model = tf.saved_model.load("models/esrgan_finetuned")
infer = model.signatures["serving_default"]
```

## Notes

- The original exploratory notebook is preserved in `notebooks/` for
  reference; the `src/` modules are a cleaned, importable refactor of it.
- Segmentation labels follow BraTS conventions `{0, 1, 2, 4}`, remapped to 4
  one-hot channels.

## License

Released under the MIT License — see [LICENSE](LICENSE).
