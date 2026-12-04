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

> **Hair and scalp:** SCIN was assessed and is insufficient for this task, so no hair model exists. See [HAIR.md](HAIR.md).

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

## Train and evaluate the skin classifier

Run from `ml/` after the dataset preparation above.

```powershell
python -m training.train        # writes ml/models/skin/
python -m training.evaluate     # writes ml/evaluation/skin/ (run once, on the final model)
```

`train` refuses to overwrite an existing `best_model.pt` unless you pass `--overwrite`
(or choose another `--output-dir`). `evaluate` likewise refuses to replace an existing result without `--overwrite`.
Useful options: `--batch-size`, `--head-epochs`, `--finetune-epochs`, `--unfreeze-blocks`, `--head-lr`,
`--finetune-lr`, `--num-workers`, `--seed`. Interrupt with Ctrl+C; completed epochs are kept.

### Model and training
- torchvision EfficientNet-B0, ImageNet weights (`IMAGENET1K_V1`), final layer replaced with 7 outputs, 224×224 input.
- Stage 1 (5 epochs): backbone frozen, only the classifier is trained (lr 1e-3).
- Stage 2 (up to 15 epochs): the last 3 feature blocks are unfrozen (lr 1e-4). Set `--unfreeze-blocks 0` to skip.
- AdamW, `CrossEntropyLoss` with inverse-frequency class weights computed from the training split only,
  `ReduceLROnPlateau` on validation macro-F1, early stopping (patience 5 per stage) on validation macro-F1.
- The best checkpoint is the epoch with the highest validation macro-F1, not the highest accuracy.
- Seeds are set for Python, NumPy and PyTorch. Results can still differ slightly between machines, and exact GPU results are not guaranteed to be bit-identical.
- CUDA is used when available, otherwise CPU. The `torch` currently installed in `ml/.venv` is a **CPU build**; for the GPU, install a CUDA build from https://pytorch.org/get-started/locally/.

### Class mapping
The prepared data has 8 diagnosis labels and the model has 7 classes (index order is in `training/config.py` and saved in `models/skin/class_mapping.json`):

| Class | Source label(s) |
|---|---|
| MEL | Melanoma, NOS |
| NV | Nevus |
| BCC | Basal cell carcinoma |
| AKIEC | Solar or actinic keratosis **and** Squamous cell carcinoma, NOS |
| BKL | Pigmented benign keratosis |
| DF | Dermatofibroma |
| VASC | Benign soft tissue proliferations - Vascular |

The AKIEC merge follows the original HAM10000 scheme (actinic keratosis plus intraepithelial carcinoma), but this file does not say whether its SCC rows are in situ, so AKIEC may include invasive SCC. The mapping is applied at load time; the split CSVs are unchanged. Lesion grouping is unaffected, so there is no leakage from merging.

### Outputs
`ml/models/skin/`: `best_model.pt`, `history.json` and `history.csv` (loss, accuracy, macro-F1 per epoch), `training_config.json`, `class_mapping.json`, `run_info.json` (seed, versions, dataset sizes and class counts, split-file hashes, class weights, training duration, git commit).

`ml/evaluation/skin/`: `evaluation_summary.json`, `classification_report.csv`, `confusion_matrix.png`, `training_history.png`, `test_predictions.csv`.

### Rules the code enforces
- `train` reads only `train.csv` and `validation.csv`. `test.csv` is opened only by `evaluate`.
- Both scripts check that no lesion or image appears in two splits. `evaluate` also checks that the train/validation CSVs still match their hashes recorded at training time.
- Classes with fewer than 30 test images are flagged in the console, the JSON and the report CSV. Per-class recall includes a 95% Wilson interval.
- Do not tune hyperparameters on test results. If you change settings after seeing them, the test set is no longer an untouched estimate.

### Limitations
See `LIMITATIONS` in `training/evaluate.py`, written into `evaluation_summary.json`. In short: a research prototype, trained on dermoscopic images only, closed 7-class set (cannot answer "none of these"), uncalibrated scores, lesion-level (not patient-level) splits, noisy labels, small test counts for DF, VASC and AKIEC, and no testing across skin tones or phone cameras.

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
