from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

import main


APP_PATH = Path(__file__).resolve().parents[1] / "main.py"


@pytest.fixture(scope="module")
def model_bundle():
    return main.load_model()


def test_parser_splits_normalizes_and_deduplicates(model_bundle):
    vocabulary = model_bundle[3]
    recognized, unknown, _ = main.parse_symptoms(
        [" Dry cough AND FEVER, cough + throat pain & weak ", "runny_nose", "zzzzzzz"],
        vocabulary,
    )

    assert recognized == ["cough", "fever", "sore_throat", "fatigue", "runny_nose"]
    assert unknown == ["zzzzzzz"]


def test_profile_validates_fields_and_ignores_blanks():
    inputs = dict.fromkeys(main.NUMERIC_FIELDS, "")
    inputs.update(age=" 27 ", temperature_c="38.5", heart_rate="fast", weight_kg="201")

    profile, messages = main.optional_profile(inputs, "Female")

    assert profile == {"age": 27.0, "temperature_c": 38.5, "gender": "Female"}
    assert any("Heart rate" in message and "number" in message for message in messages)
    assert any("Weight" in message and "between" in message for message in messages)


def test_feature_row_uses_saved_order_and_profile_values(model_bundle):
    _, _, columns, vocabulary, metadata = model_bundle
    row, defaulted = main.build_feature_row(
        ["fever", "cough"],
        {"gender": "Male", "symptom_duration_days": 2.0},
        columns,
        vocabulary,
        metadata["defaults"],
    )

    assert row.columns.tolist() == columns
    assert row.at[0, "fever"] == row.at[0, "cough"] == 1
    assert row.at[0, "headache"] == row.at[0, "gender"] == 0
    assert row.at[0, "symptom_duration_days"] == 2.0
    assert set(defaulted) == set(main.PROFILE_FIELDS) - {"gender", "symptom_duration_days"}


@pytest.mark.parametrize("symptoms", [["fever"], ["fever", "cough"], ["cough"], ["headache"]])
def test_symptom_only_prediction_returns_ranked_conditions_and_defaults(model_bundle, symptoms):
    model, encoder, columns, vocabulary, metadata = model_bundle
    result = main.predict(model, encoder, columns, vocabulary, metadata, symptoms, {})
    predictions = result["predictions"]
    scores = [item["confidence"] for item in predictions]
    conditions = [item["condition"] for item in predictions]

    assert len(predictions) == 5
    assert scores == sorted(scores, reverse=True)
    assert all(0 <= score <= 1 for score in scores)
    assert len(set(conditions)) == len(conditions)
    assert set(conditions).issubset(encoder.classes_)
    assert conditions[0] != "Type 2 Diabetes"
    assert set(result["defaulted_fields"]) == set(main.PROFILE_FIELDS)
    assert result["symptoms_only"]
    assert metadata["defaults"]["symptom_duration_days"] < 14


def start_app():
    app = AppTest.from_file(str(APP_PATH), default_timeout=20).run()
    assert not app.exception
    assert len(app.multiselect) == 1
    return app


def click(app, label):
    next(button for button in app.button if button.label == label).click().run()
    assert not app.exception


def test_app_renders_and_blocks_empty_submission():
    app = start_app()
    symptoms = app.multiselect[0]

    assert symptoms.label == "Your symptoms"
    assert symptoms.value == []
    assert symptoms.options == sorted(symptoms.options, key=str.casefold)
    assert symptoms.options[0] != "fever"

    click(app, "See condition scores")

    assert any("Please enter at least one symptom" in message.value for message in app.error)
    assert not app.get("html")
    assert all(button.label != "Save result" for button in app.button)


def test_app_handles_unrecognized_symptoms():
    app = start_app()
    app.multiselect[0].set_value(["zzzzzzz"])

    click(app, "See condition scores")

    assert any("couldn't match" in message.value for message in (*app.info, *app.error))
    assert [message.value for message in app.error] == ["Unable to predict conditions at this time"]
    assert all(button.label != "Save result" for button in app.button)


@pytest.mark.parametrize("entry", [",", "and", "!?"])
def test_app_treats_empty_phrases_as_missing_symptoms(entry):
    app = start_app()
    app.multiselect[0].set_value([entry])

    click(app, "See condition scores")

    assert any("Please enter at least one symptom" in message.value for message in app.error)
    assert all(button.label != "Save result" for button in app.button)


def test_app_scores_fever_alone_with_a_low_information_notice():
    app = start_app()
    app.multiselect[0].set_value(["fever"])

    click(app, "See condition scores")

    assert len(app.get("progress")) == 5
    assert any("Low-information result" in message.value for message in app.info)
    assert any("few exact matches" in message.value for message in app.warning)
    assert any(button.label == "Save result" for button in app.button)


def test_app_handles_invalid_profile():
    app = start_app()
    app.multiselect[0].set_value(["fever", "cough"])
    app.text_input(key="age").set_value("invalid")

    click(app, "See condition scores")

    assert any("Age (years) must be a number" in message.value for message in app.error)
    assert all(button.label != "Save result" for button in app.button)


def test_app_scores_and_saves_a_result():
    app = start_app()
    app.multiselect[0].set_value(["fever", "cough"])

    click(app, "See condition scores")

    assert any("Condition scores" in header.value for header in app.header)
    assert len(app.get("progress")) == 5
    assert any("Low-information result" in message.value for message in app.info)
    assert "scrollIntoView" in app.get("html")[0].proto.body

    click(app, "Save result")

    assert any("Saved for this Streamlit session" in message.value for message in app.success)
    assert not app.get("html")
    saved = app.session_state["saved_results"]
    assert len(saved) == 1
    assert saved[0]["symptoms"] == ["fever", "cough"]
    assert len(saved[0]["predictions"]) == 5


@pytest.mark.parametrize("failure", ["exception", "empty"])
def test_app_handles_a_model_prediction_error(model_bundle, monkeypatch, failure):
    model = model_bundle[0]

    def broken_predict_proba(self, features):
        if failure == "exception":
            raise RuntimeError("simulated prediction failure")
        return np.empty((1, 0))

    app = start_app()
    app.multiselect[0].set_value(["fever", "cough"])
    click(app, "See condition scores")
    assert len(app.get("progress")) == 5

    monkeypatch.setattr(type(model), "predict_proba", broken_predict_proba)
    click(app, "See condition scores")

    assert [message.value for message in app.error] == ["Unable to predict conditions at this time"]
    assert not app.get("progress")
    assert all(button.label != "Save result" for button in app.button)
