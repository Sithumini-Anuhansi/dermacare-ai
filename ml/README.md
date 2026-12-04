# ML

PyTorch code for DermaCare AI. **No model has been trained yet and no predictions are produced.**
Nothing here is a diagnosis tool.

```
ml/
├── datasets/skin/
│   ├── images/                    # HAM10000 JPGs (git-ignored, never modified)
│   ├── HAM10000_metadata.csv
│   └── prepared/                  # generated outputs (see below)
├── preprocessing/
│   ├── prepare_skin_dataset.py    # inspection + leakage-safe splits
│   ├── transforms.py              # resize 224, RGB, ImageNet normalisation, augmentation
│   └── dataset.py                 # PyTorch Dataset over the split CSVs
├── notebooks/  evaluation/  models/  scripts/   # empty for now
└── requirements.txt
```

## Setup

From `ml/`:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

`torch` and `torchvision` are only needed for `transforms.py` and `dataset.py`. The preparation
script needs just numpy, pandas, scikit-learn, matplotlib and Pillow.

## Where to put the data

- Images: `ml/datasets/skin/images/` (files named `<image_id>.jpg`, e.g. `ISIC_0024306.jpg`)
- Metadata: `ml/datasets/skin/HAM10000_metadata.csv`

Two metadata layouts are supported: the ISIC archive export (`isic_id`, `diagnosis_1/2/3`, `lesion_id`)
and the original Harvard Dataverse file (`image_id`, `dx`, `lesion_id`). The file currently in the
project is the ISIC layout.

## Run

```powershell
python -m preprocessing.prepare_skin_dataset
```

Options: `--data-dir`, `--output-dir`, `--seed` (default 42), `--workers`.
It decodes every image, so it takes a minute or two.

Outputs in `ml/datasets/skin/prepared/`:

| File | Content |
|---|---|
| `train.csv`, `validation.csv`, `test.csv` | image_id, lesion_id, label, label_source, image_path, age, sex, site, width, height |
| `dataset_summary.csv` | long-format table (section, metric, value) of every statistic reported |
| `class_distribution.png` | overall class counts and class share per split |
| `label_map.json` | class name to index |
| `dataset_report.txt` | the full console report, including quality issues |
| `problem_images.csv` | only written if images are missing or corrupted |

## How the data is split

- 70% train, 15% validation, 15% test (8202 / 1759 / 1759 images), seed 42.
- `StratifiedGroupKFold` (20 folds: 14 train, 3 validation, 3 test), grouped by `lesion_id` and
  stratified by label. All images of one lesion stay in one split, and class proportions match
  the full dataset within about 0.5 percentage points.
- The script asserts that no lesion or image appears in two splits.
- Rows with a missing label or an unreadable image are excluded, never guessed.
- Original images are only read. Resizing, RGB conversion, normalisation and augmentation happen
  on the fly in `transforms.py`. Augmentation (flips, rotation up to 20°, mild colour jitter) is
  for the training split only.

## Dataset findings (from the current files)

- 11,720 metadata rows, all 11,720 images present and readable, no duplicate ids, no unlisted images. All are 600×450.
- 8 classes: Nevus 7737, Pigmented benign keratosis 1338, Melanoma 1305, Basal cell carcinoma 622,
  Squamous cell carcinoma 229, Vascular lesions 180, Dermatofibroma 160, Actinic keratosis 149.
- Quality issues:
  1. **Severe imbalance.** Nevus is 52 times larger than the smallest class. Use class weights or balanced sampling and report per-class metrics, not accuracy alone.
  2. **No patient identifier.** Grouping is by `lesion_id`. Two lesions from one patient can land in different splits, so results may be slightly optimistic.
  3. **180 rows have no `diagnosis_3`.** They are all "Benign soft tissue proliferations - Vascular" at `diagnosis_2`, which is used as their label (recorded in the `label_source` column).
  4. **Noisy labels.** Only 53.1% are histopathology-confirmed. 36.2% rely on serial imaging showing no change, 10.0% on single-image expert consensus, 0.7% on confocal microscopy.
  5. **Limited domain.** All images but one are labelled dermoscopic, from clinics. A model trained on them may not work on ordinary phone photos, and it covers only these 8 lesion types.
  6. Missing metadata values (age 3.3%, sex 2.9%, body site 5.0%) are left as missing.
- The label set differs from the classic 7-class HAM10000 (`akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`) and the file has 11,720 images, not 10,015. Check that this is the dataset version you intended.
