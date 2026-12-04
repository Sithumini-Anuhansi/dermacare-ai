# Hair and scalp module

**Status: no hair/scalp model has been trained, and none should be trained on SCIN.** The pipeline measured
SCIN, found it far too small for this task, and refused to produce splits or a model. The training and
evaluation code (MobileNetV3-Small) is finished and tested, and is waiting for a suitable dataset.

The app's Hair screening therefore still only checks the image file. Nothing here is a diagnosis tool.

## What SCIN contains (measured on the real files)

Source: [SCIN](https://github.com/google-research-datasets/scin), 5,033 crowdsourced cases and 10,407 images
from US internet users, with dermatologist labels. Metadata was read from the public bucket the same way
`scin_demo.ipynb` does, over HTTPS without Google login.

| Question | Finding |
|---|---|
| Is there a scalp or hair-location field? | **No.** The only location field is `head_or_neck` (737 cases), and it is mostly facial conditions. |
| Cases with any hair-specific annotation | **31 of 5,033 (0.6%)** |
| Cases with a dermatologist label at all | 3,061 of 5,033. 1,972 have none (ungradable or no condition assigned). |
| Generic conditions that *can* be scalp (seborrheic dermatitis, psoriasis, tinea, folliculitis, eczema) | Present, but with no way to tell scalp from face or body. Excluded rather than guessed. |

Supported categories, built only from annotations that exist (rules in `preprocessing/prepare_hair_dataset.py`):

| Category | Rule | Cases | Images | Needed |
|---|---|---|---|---|
| ALOPECIA | Dermatologist diagnosis with weight ≥ 0.5: any "alopecia" | 1 | 2 | 200 |
| HAIR_FOLLICLE_DISORDER | Folliculitis decalvans, acne keloidalis, perifolliculitis, agminate folliculitis, ingrown hair | 2 | 6 | 200 |
| LICE_INFESTATION | Dermatosis caused by lice | 0 | 0 | 200 |
| SELF_REPORTED_HAIR_LOSS | Contributor chose "hair loss", with no hair-specific dermatologist diagnosis. This is a symptom the person reported, not a diagnosis. | 11 | 19 | 200 |

Excluded and counted: 12 cases that reported "other hair problem" (too mixed to be a class), 5 cases where a
hair diagnosis was only a minor differential, and all site-ambiguous generic diagnoses.

**Verdict: insufficient.** The largest category has 11 cases against the 200-case minimum, and no category reaches
it. The minimum of 200 independent cases per class gives about 30 test cases per class at a 15% test share, the same
floor the skin evaluation uses to flag unreliable metrics. With 1 to 11 cases, any accuracy figure would be noise, so
no splits are written and the trainer refuses to start. Nothing was oversampled or synthesised.

Image inspection of the 63 images belonging to the 31 hair-annotated cases: all readable, no byte-identical duplicates,
shortest side 403 px (median 850 px), 31 close-ups, 18 angled and 14 at a distance. 16 of the 31 cases have no dermatologist label,
so their quality was not rated by a clinician. Image quality is not the limiting factor. Quantity and labels are.

Other SCIN limitations: no patient identifier (grouping is by submission, `case_id`), crowdsourced phone photos, a skew
toward short-duration inflammatory and infectious conditions, and no labelled androgenetic alopecia, alopecia areata,
telogen effluvium, dandruff or tinea capitis.

Full report: `ml/evaluation/hair/dataset_feasibility_report.txt` and `dataset_feasibility.json`.

## Recommended next step: a more suitable dataset

SCIN cannot support this module. A usable dataset needs, at minimum:
- Labelled hair/scalp conditions, with the scalp or hair region recorded.
- At least 200 independent cases per class, ideally more, so the test set has about 30 or more cases per class.
- Clinician-confirmed labels, and a patient identifier so splits can be patient-level.
- Photos similar to what users will upload (phone or consumer photos), or an explicit plan for the gap.
- A licence that allows this use.
- Healthy-scalp and "other" examples, so the model has something to say besides a disease name.

I could not verify an open dataset that meets all of this. These are leads to evaluate, not confirmed sources:
- The authors of [Hair and Scalp Disease Detection using Machine Learning and Image Processing](https://arxiv.org/abs/2301.00122) say they created a scalp-image dataset (alopecia, psoriasis, folliculitis). Check whether it is downloadable, how it was labelled and how it is licensed.
- Hugging Face has hair-loss image sets, such as [ud-medical/male-hair-loss-dataset](https://huggingface.co/datasets/ud-medical/male-hair-loss-dataset) (Norwood-Hamilton stages) and [UniDataPro/women-hair-loss-dataset](https://huggingface.co/datasets/UniDataPro/women-hair-loss-dataset). These describe hair-loss stages, not diseases, and look like vendor sample sets, so check size, licence and labelling first.
- Kaggle scalp-condition sets are used in several student papers. Reported accuracies near 99% usually point to duplicate or leaked images, so check for duplicates before trusting any of them.
- Published trichoscopy studies, such as [this Korean androgenetic alopecia cohort](https://pmc.ncbi.nlm.nih.gov/articles/PMC12362284/) (318 images, dermatologist-labelled), are not downloadable. The realistic route to good data is a data-sharing agreement with a dermatology clinic or research group.

## Pipeline (ready for a suitable dataset)

From `ml/`, with the environment from `ml/README.md`:

```powershell
python -m preprocessing.prepare_hair_dataset   # inspects SCIN, writes the feasibility report, splits only if sufficient
python -m training.hair_train                  # MobileNetV3-Small; refuses unless the dataset is certified sufficient
python -m training.hair_evaluate               # run once, on the final model
pytest tests                                   # rules, splitter and training-gate tests
```

### Using another dataset
`hair_train` accepts `--splits-dir` pointing at a folder with:
- `train.csv`, `validation.csv`, `test.csv`, with columns `image_id`, `lesion_id` (the grouping key: patient if you have one, otherwise case), `label`, `image_path` (relative to `images_root`).
- `label_map.json` (class name to index).
- `dataset_manifest.json` with `"feasible": true`, `"images_root"`, `"source"`, `"grouping"`, `"seed"`.

Create the splits so that no patient (or case) appears in more than one split. The trainer and evaluator re-check
for shared groups and images, and the evaluator checks that the training split files have not changed.

### Model and training
- torchvision MobileNetV3-Small with ImageNet weights (`IMAGENET1K_V1`), the last layer replaced with one output per supported class, 224×224 input, ImageNet normalisation.
- Stage 1 trains only the classifier with the backbone frozen (5 epochs, lr 1e-3). Stage 2 unfreezes the last 3 feature blocks (up to 15 epochs, lr 1e-4).
- AdamW, class-weighted cross-entropy (weights from the training split only), `ReduceLROnPlateau` and early stopping on validation macro-F1, seeded runs (seed 42). Augmentation (flips, rotation, mild colour jitter) applies to training only.
- Only `train.csv` and `validation.csv` are read in training. The test split is opened only by `hair_evaluate`.

### Outputs
`ml/models/hair/`: `best_model.pt`, `class_mapping.json`, `training_config.json`, `history.json` and `history.csv`, `split_info.json`, `run_info.json`.
`ml/evaluation/hair/`: `evaluation_summary.json`, `classification_report.csv`, `confusion_matrix.png`, `training_history.png`, `test_predictions.csv`. Metrics are accuracy, macro precision, recall and F1, weighted F1, and per-class results with recall confidence intervals. Classes with fewer than 30 test cases are flagged.

### How the code was checked
- Unit tests (`ml/tests/test_hair_pipeline.py`) cover the category rules, the case-grouped splitter and the training gate. They use hand-built metadata rows only. No images were created.
- A short run of the trainer and evaluator on a small subset of the existing skin images and labels, as a stand-in, confirmed that the MobileNetV3-Small code runs end to end. Its numbers are meaningless and were deleted. They are not hair results.
- The skin model code was re-run the same way after two small default-argument changes to shared helpers (`compute_class_weights`, `run_epoch`, `plot_confusion`) and still works. No skin checkpoint or result was touched.

### Limitations (apply to any future hair model)
Research prototype, not a diagnosis. It only knows its training categories, will assign one of them to any image
(including healthy scalp), has uncalibrated scores, and is evaluated at case level, not patient level, unless the new dataset provides patient IDs.
