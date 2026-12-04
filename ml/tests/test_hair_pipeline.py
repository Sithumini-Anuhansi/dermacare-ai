"""Tests for the hair/scalp pipeline logic.

The tables below are hand-built METADATA ROWS used only to test the rules and the splitter. No images are
created, and nothing here is data, a result or a statement about SCIN or any model.
"""

import json

import pandas as pd
import pytest

from preprocessing.prepare_hair_dataset import assign_category, write_splits
from training.hair_train import load_certified_splits


def row(weighted=None, related=None):
    return pd.Series({"weighted": weighted or {}, "related_category": related})


# ------------------------------------------------------------------------------- category rules
def test_dominant_hair_specific_diagnosis_is_assigned():
    assert assign_category(row({"Traction alopecia": 0.7, "Eczema": 0.3}))[0] == "ALOPECIA"
    assert assign_category(row({"Acne keloidalis": 1.0}))[0] == "HAIR_FOLLICLE_DISORDER"


def test_minor_differential_is_excluded():
    cat, reason = assign_category(row({"Eczema": 0.8, "Traction alopecia": 0.2}))
    assert cat is None and "minor differential" in reason


def test_conflicting_hair_categories_are_excluded():
    cat, reason = assign_category(row({"Traction alopecia": 0.5, "Acne keloidalis": 0.5}))
    assert cat is None and "conflicting" in reason


def test_generic_scalp_compatible_diagnoses_are_never_hair_classes():
    for name in ["Seborrheic Dermatitis", "Psoriasis", "Tinea", "Folliculitis", "Eczema"]:
        assert assign_category(row({name: 1.0}))[0] is None


def test_self_reported_categories():
    assert assign_category(row({}, "HAIR_LOSS"))[0] == "SELF_REPORTED_HAIR_LOSS"
    cat, reason = assign_category(row({}, "OTHER_HAIR_PROBLEM"))
    assert cat is None and "heterogeneous" in reason
    assert assign_category(row({}, "RASH")) == (None, "not hair-relevant")


def test_dermatologist_diagnosis_takes_precedence_over_self_report():
    assert assign_category(row({"Traction alopecia": 1.0}, "OTHER_HAIR_PROBLEM"))[0] == "ALOPECIA"


# ------------------------------------------------------------------------------- splitting
def test_splits_never_share_a_case(tmp_path):
    rows = []
    for cat in ("ALOPECIA", "HAIR_FOLLICLE_DISORDER"):
        for case in range(120):
            for k in range(1 + case % 3):  # 1 to 3 images per case
                rows.append({"case_id": f"{cat}-{case}", "category": cat, "image_file": f"{cat}-{case}-{k}.png",
                             "image_path": f"images/{cat}-{case}-{k}.png", "shot_type": "CLOSE_UP", "width": 500, "height": 500})
    sizes = write_splits(pd.DataFrame(rows), ["ALOPECIA", "HAIR_FOLLICLE_DISORDER"], 42, tmp_path)

    parts = {s: pd.read_csv(tmp_path / f"{s}.csv") for s in ("train", "validation", "test")}
    assert sum(sizes.values()) == len(rows)
    groups = {s: set(df.lesion_id) for s, df in parts.items()}
    assert not groups["train"] & groups["validation"]
    assert not groups["train"] & groups["test"]
    assert not groups["validation"] & groups["test"]
    for df in parts.values():
        assert set(df.label) == {"ALOPECIA", "HAIR_FOLLICLE_DISORDER"}  # both classes in every split
    assert json.loads((tmp_path / "label_map.json").read_text()) == {"ALOPECIA": 0, "HAIR_FOLLICLE_DISORDER": 1}


# ------------------------------------------------------------------------------- training gate
def test_trainer_refuses_an_infeasible_dataset(tmp_path):
    (tmp_path / "dataset_manifest.json").write_text(
        json.dumps({"feasible": False, "cases_per_category": {"A": 1}, "min_cases_per_class": 200, "min_classes": 2}),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit) as exc:
        load_certified_splits(tmp_path)
    assert "refused" in str(exc.value)


def test_trainer_refuses_when_not_prepared(tmp_path):
    with pytest.raises(SystemExit):
        load_certified_splits(tmp_path)
