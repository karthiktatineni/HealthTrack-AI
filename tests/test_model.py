import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

import main


def test_model_bundle_matches_the_source_data():
    _, encoder, features, vocabulary, metadata = main.load_model()

    assert list(encoder.classes_) == metadata["classes"]
    assert features == metadata["feature_columns"]
    assert vocabulary == metadata["symptom_columns"]
    assert main.sha256_file(main.ROOT / "data" / "symptom_dataset.csv") == metadata[
        "dataset_sha256"
    ]
    assert all(
        main.sha256_file(main.ARTIFACT_DIR / name) == digest
        for name, digest in metadata["artifact_sha256"].items()
    )


def test_load_rejects_a_modified_artifact_before_deserialization(tmp_path, monkeypatch):
    metadata = json.loads((main.ARTIFACT_DIR / "metadata.json").read_text(encoding="utf-8"))
    (tmp_path / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    (tmp_path / "health_model.pkl").write_bytes(b"modified artifact")

    def unexpected_load(*args, **kwargs):
        pytest.fail("Model deserialization started before the hashes were checked")

    monkeypatch.setattr(main, "ARTIFACT_DIR", tmp_path)
    monkeypatch.setattr(main.joblib, "load", unexpected_load)

    with pytest.raises(RuntimeError, match="integrity check failed: health_model.pkl"):
        main.load_model.__wrapped__()


def test_model_scores_every_standalone_symptom():
    model, encoder, features, vocabulary, metadata = main.load_model()
    rows = [
        main.build_feature_row([symptom], {}, features, vocabulary, metadata["defaults"])[0]
        for symptom in vocabulary
    ]
    scores = model.predict_proba(pd.concat(rows, ignore_index=True))

    assert scores.shape == (len(vocabulary), len(encoder.classes_))
    assert np.isfinite(scores).all()
    assert ((0 <= scores) & (scores <= 1)).all()
    np.testing.assert_allclose(scores.sum(axis=1), 1.0, atol=1e-6)


def test_exported_model_reproduces_holdout_metrics():
    model, encoder, features, vocabulary, metadata = main.load_model()
    data = pd.read_csv(main.ROOT / "data" / "symptom_dataset.csv")
    evaluation = metadata["evaluation"]
    train, holdout = train_test_split(
        data,
        test_size=evaluation["test_size"],
        random_state=evaluation["seed"],
        stratify=data["condition"],
    )
    x_holdout = holdout[features].copy()
    x_holdout["gender"] = x_holdout["gender"].map({"Male": 0, "Female": 1})
    labels = encoder.transform(holdout["condition"])
    predictions = model.predict(x_holdout)

    assert set(train["patient_id"]).isdisjoint(holdout["patient_id"])
    assert len(train) == evaluation["original_train_rows"]
    assert len(holdout) == evaluation["original_holdout_rows"]
    assert accuracy_score(labels, predictions) == pytest.approx(evaluation["holdout_accuracy"])
    assert f1_score(labels, predictions, average="macro") == pytest.approx(
        evaluation["holdout_macro_f1"]
    )
    singletons = data[vocabulary].eq(1).sum(axis=1).eq(1)
    assert not (singletons & data["fever"].eq(1)).any()
    assert metadata["original_train_symptom_pattern_counts"].get("fever", 0) == 0
    assert metadata["symptom_pattern_counts"]["fever"] > 0


def test_generated_single_symptoms_came_from_original_training_rows():
    _, _, _, vocabulary, metadata = main.load_model()
    data = pd.read_csv(main.ROOT / "data" / "symptom_dataset.csv")
    evaluation = metadata["evaluation"]
    augmentation = metadata["augmentation"]
    train, _ = train_test_split(
        data,
        test_size=evaluation["test_size"],
        random_state=evaluation["seed"],
        stratify=data["condition"],
    )
    generated_path = main.ROOT / augmentation["csv_path"]
    generated = pd.read_csv(generated_path)
    source = train.set_index("patient_id").loc[generated["source_patient_id"]]

    assert main.sha256_file(generated_path) == augmentation["csv_sha256"]
    assert len(generated) == augmentation["generated_train_rows"]
    assert set(generated["data_origin"]) == {"synthetic_training_singleton"}
    assert generated["condition"].tolist() == source["condition"].tolist()
    assert generated[vocabulary].sum(axis=1).eq(1).all()
    assert (generated[vocabulary].to_numpy() <= source[vocabulary].to_numpy()).all()

    fever = generated.loc[generated["fever"].eq(1), "condition"]
    assert len(fever) == augmentation["generated_train_fever_only_rows"]
    assert fever.value_counts().to_dict() == augmentation["generated_fever_only_by_condition"]
