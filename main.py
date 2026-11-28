"""Streamlit symptom checker for an educational model trained on mock data."""

from __future__ import annotations

import difflib
import hashlib
import json
import logging
import re
import unicodedata
import warnings
from datetime import datetime
from pathlib import Path
from time import monotonic_ns
from typing import Any

import joblib
import pandas as pd
import streamlit as st
from sklearn.exceptions import InconsistentVersionWarning

ROOT = Path(__file__).resolve().parent
ARTIFACT_DIR = ROOT / "artifacts"
PROFILE_FIELDS = [
    "age",
    "gender",
    "height_cm",
    "weight_kg",
    "temperature_c",
    "heart_rate",
    "systolic_bp",
    "diastolic_bp",
    "spo2",
    "symptom_duration_days",
]
NUMERIC_FIELDS = {
    "age": ("Age (years)", 0, 110),
    "height_cm": ("Height (cm)", 40, 230),
    "weight_kg": ("Weight (kg)", 2, 200),
    "temperature_c": ("Temperature (°C)", 34, 45),
    "heart_rate": ("Heart rate (bpm)", 20, 250),
    "symptom_duration_days": ("Symptom duration (days)", 0, 365),
}
LOGGER = logging.getLogger(__name__)
PREDICTION_ERROR = "Unable to predict conditions at this time"
SCROLL_TO_RESULTS = """
<script>
requestAnimationFrame(() => {
    const heading = document.getElementById("condition-scores");
    if (!heading) return;
    const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    heading.scrollIntoView({ behavior: reducedMotion ? "instant" : "smooth", block: "start" });
});
</script>
"""

SYNONYMS = {
    "high temperature": "fever",
    "high fever": "fever",
    "breathlessness": "shortness_of_breath",
    "shortness of breath": "shortness_of_breath",
    "stomach pain": "abdominal_pain",
    "tummy ache": "abdominal_pain",
    "throwing up": "vomiting",
    "loose motions": "diarrhea",
    "loose motion": "diarrhea",
    "tired": "fatigue",
    "tiredness": "fatigue",
    "runny nose": "runny_nose",
    "sore throat": "sore_throat",
    "body ache": "body_ache",
    "itchy eyes": "itchy_eyes",
    "frequent urination": "frequent_urination",
    "burning urination": "burning_urination",
    "loss of smell": "loss_of_smell",
    "swollen glands": "swollen_glands",
    "light sensitivity": "light_sensitivity",
    "chest pain": "chest_pain",
    "joint pain": "joint_pain",
    "back pain": "back_pain",
    "loss of appetite": "loss_of_appetite",
    "excessive thirst": "excessive_thirst",
    "blurred vision": "blurred_vision",
    "stuffy nose": "runny_nose",
    "nauseous": "nausea",
    "dizzy": "dizziness",
    "cold": "runny_nose",
    "dry cough": "cough",
    "throat pain": "sore_throat",
    "stomach ache": "abdominal_pain",
    "chest tightness": "chest_pain",
    "burning pee": "burning_urination",
    "thirsty": "excessive_thirst",
    "muscle pain": "body_ache",
    "sneeze": "sneezing",
    "aching joints": "joint_pain",
    "weak": "fatigue",
}


def sha256_file(path: Path) -> str:
    """Return a file's SHA-256 digest before loading a local model artifact."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@st.cache_resource
def load_model() -> tuple[Any, Any, list[str], list[str], dict[str, Any]]:
    """Load the checked-in artifacts once and verify their recorded hashes."""
    metadata = json.loads((ARTIFACT_DIR / "metadata.json").read_text(encoding="utf-8"))
    artifact_names = (
        "health_model.pkl",
        "label_encoder.pkl",
        "feature_columns.pkl",
        "symptom_columns.pkl",
    )
    paths = {name: ARTIFACT_DIR / name for name in artifact_names}
    for name, path in paths.items():
        expected = metadata["artifact_sha256"].get(name)
        if not path.is_file() or sha256_file(path) != expected:
            raise RuntimeError(f"Model artifact integrity check failed: {name}")

    with warnings.catch_warnings(record=True) as load_warnings:
        warnings.simplefilter("always", InconsistentVersionWarning)
        model = joblib.load(paths["health_model.pkl"])
        encoder = joblib.load(paths["label_encoder.pkl"])
        feature_columns = joblib.load(paths["feature_columns.pkl"])
        vocabulary = joblib.load(paths["symptom_columns.pkl"])
    for item in load_warnings:
        if issubclass(item.category, InconsistentVersionWarning):
            LOGGER.warning("Model artifact version warning: %s", item.message)

    if list(feature_columns) != metadata["feature_columns"]:
        raise RuntimeError("Model feature order does not match metadata")
    if model.n_features_in_ != len(feature_columns):
        raise RuntimeError("Model feature count does not match the saved feature list")
    return model, encoder, list(feature_columns), list(vocabulary), metadata


def normalize_phrase(value: str) -> str:
    """Normalize casing, Unicode and separators for a symptom phrase."""
    normalized = unicodedata.normalize("NFKC", value).casefold().strip().replace("_", " ")
    return " ".join(normalized.split())


def parse_symptoms(
    entries: list[str], vocabulary: list[str]
) -> tuple[list[str], list[str], list[str]]:
    """Split and map user phrases to model features, returning unknowns and suggestions."""
    normalized_vocabulary = {normalize_phrase(item): item for item in vocabulary}
    synonyms = {normalize_phrase(key): value for key, value in SYNONYMS.items()}
    recognized: list[str] = []
    unknown: list[str] = []
    suggestions: list[str] = []

    for entry in entries:
        phrases = re.split(r"\s*(?:,|\band\b|\+|&)\s*", entry, flags=re.IGNORECASE)
        for phrase in phrases:
            phrase = phrase.strip()
            query = normalize_phrase(phrase)
            if not any(char.isalnum() for char in query):
                continue
            feature = synonyms.get(query, normalized_vocabulary.get(query))
            if feature is None:
                close = difflib.get_close_matches(
                    query, sorted(normalized_vocabulary), n=1, cutoff=0.8
                )
                feature = normalized_vocabulary[close[0]] if close else None
            if feature and feature not in recognized:
                recognized.append(feature)
            elif not feature and phrase not in unknown:
                unknown.append(phrase)
                close = difflib.get_close_matches(
                    query, sorted(normalized_vocabulary), n=3, cutoff=0.8
                )
                suggestions.extend(normalized_vocabulary[item] for item in close)
    return recognized, unknown, list(dict.fromkeys(suggestions))


def build_feature_row(
    symptoms: list[str],
    profile: dict[str, float | str],
    feature_columns: list[str],
    vocabulary: list[str],
    defaults: dict[str, Any],
) -> tuple[pd.DataFrame, list[str]]:
    """Build the ordered pandas row expected by the preserved pipeline."""
    row: dict[str, Any] = {name: 0 for name in vocabulary}
    for symptom in symptoms:
        row[symptom] = 1
    defaulted: list[str] = []
    for field in feature_columns:
        if field in row:
            continue
        value = profile.get(field)
        if value is None:
            value = defaults[field]
            defaulted.append(field)
        row[field] = int(value == "Female") if field == "gender" else value
    return pd.DataFrame([[row[name] for name in feature_columns]], columns=feature_columns), defaulted


def optional_profile(values: dict[str, str], gender: str) -> tuple[dict[str, float | str], list[str]]:
    """Parse optional text measurements and return field-specific validation errors."""
    profile: dict[str, float | str] = {}
    errors: list[str] = []
    for field, (label, minimum, maximum) in NUMERIC_FIELDS.items():
        raw = values[field].strip()
        if not raw:
            continue
        try:
            parsed = float(raw)
        except ValueError:
            errors.append(f"{label} must be a number.")
            continue
        if not minimum <= parsed <= maximum:
            errors.append(f"{label} must be between {minimum} and {maximum}.")
            continue
        profile[field] = parsed
    if gender != "Not provided":
        profile["gender"] = gender
    return profile, errors


def predict(
    model: Any,
    encoder: Any,
    feature_columns: list[str],
    vocabulary: list[str],
    metadata: dict[str, Any],
    symptoms: list[str],
    profile: dict[str, float | str],
) -> dict[str, Any]:
    """Return five ranked model scores and the defaults used for this request."""
    row, defaulted = build_feature_row(
        symptoms, profile, feature_columns, vocabulary, metadata["defaults"]
    )
    scores = model.predict_proba(row)[0]
    if scores.size == 0:
        raise ValueError("The model returned no condition scores")
    order = scores.argsort()[::-1][:5]
    results = [
        {
            "condition": str(encoder.inverse_transform([int(model.classes_[index])])[0]),
            "confidence": float(scores[index]),
        }
        for index in order
    ]
    selected = set(symptoms)
    signature = "|".join(feature for feature in vocabulary if feature in selected)
    original_patterns = metadata.get(
        "original_train_symptom_pattern_counts", metadata.get("symptom_pattern_counts", {})
    )
    support = original_patterns.get(signature, 0)
    return {
        "predictions": results,
        "defaulted_fields": defaulted,
        "symptoms_only": set(PROFILE_FIELDS).issubset(defaulted),
        "training_pattern_support": support,
    }


def main() -> None:
    """Render the symptom checker and session-only saved result list."""
    st.set_page_config(page_title="HealthTrack AI", page_icon="🩺", layout="centered")
    st.title("HealthTrack AI")
    st.caption("Explore condition scores from a model trained on mock data.")
    st.warning("For information only. This is not medical advice and does not diagnose any condition.")

    if "saved_results" not in st.session_state:
        st.session_state.saved_results = []
    if "current_result" not in st.session_state:
        st.session_state.current_result = None

    try:
        model, encoder, feature_columns, vocabulary, metadata = load_model()
    except Exception:
        LOGGER.exception("Could not load the model bundle")
        st.error("The model could not be loaded. Check that the model bundle is available.")
        st.stop()

    display_names = {item: item.replace("_", " ") for item in vocabulary}
    sorted_vocabulary = sorted(vocabulary, key=lambda item: display_names[item].casefold())
    with st.form("symptom_form"):
        selections = st.multiselect(
            "Your symptoms",
            options=sorted_vocabulary,
            format_func=lambda item: display_names.get(str(item), str(item)),
            accept_new_options=True,
            max_selections=20,
            select_all=False,
            placeholder="Search or add symptoms",
            help="Choose suggestions or add a phrase. Separate multiple symptoms with commas, +, & or ‘and’.",
        )
        st.subheader("Vitals and profile")
        st.caption("These fields are optional. Blank values use cleaned-dataset medians.")
        first_row = st.columns(2)
        with first_row[0]:
            age = st.text_input("Age (years)", placeholder="Years", key="age")
        with first_row[1]:
            gender = st.selectbox("Gender", ["Not provided", "Female", "Male"])
        second_row = st.columns(2)
        with second_row[0]:
            height = st.text_input("Height (cm)", placeholder="cm", key="height_cm")
        with second_row[1]:
            weight = st.text_input("Weight (kg)", placeholder="kg", key="weight_kg")
        third_row = st.columns(2)
        with third_row[0]:
            temperature = st.text_input("Temperature (°C)", placeholder="°C", key="temperature_c")
        with third_row[1]:
            heart_rate = st.text_input("Heart rate (bpm)", placeholder="bpm", key="heart_rate")
        duration = st.text_input("Symptom duration (days)", placeholder="Days", key="symptom_duration_days")
        submitted = st.form_submit_button("See condition scores", type="primary")

    if submitted:
        recognized, unknown, suggestions = parse_symptoms(list(selections), vocabulary)
        if not recognized and not unknown:
            st.session_state.current_result = None
            st.error("Please enter at least one symptom")
        elif not recognized:
            st.session_state.current_result = {
                "no_prediction": True,
                "message": "We couldn't match those symptoms to the model vocabulary.",
                "unknown": unknown,
                "suggestions": suggestions,
            }
        else:
            profile, errors = optional_profile(
                {
                    "age": age,
                    "height_cm": height,
                    "weight_kg": weight,
                    "temperature_c": temperature,
                    "heart_rate": heart_rate,
                    "symptom_duration_days": duration,
                },
                gender,
            )
            if errors:
                st.session_state.current_result = None
                for message in errors:
                    st.error(message)
            else:
                try:
                    result = predict(
                        model,
                        encoder,
                        feature_columns,
                        vocabulary,
                        metadata,
                        recognized,
                        profile,
                    )
                except Exception:
                    LOGGER.exception("Prediction failed")
                    st.session_state.current_result = None
                    st.error(PREDICTION_ERROR)
                else:
                    result.update(
                        {
                            "symptoms": recognized,
                            "unknown": unknown,
                            "suggestions": suggestions,
                        }
                    )
                    st.session_state.current_result = result

    result = st.session_state.current_result
    if result:
        st.divider()
        st.header("Condition scores", anchor="condition-scores")
        st.caption("These percentages are model scores, not diagnostic probabilities.")
        if result.get("no_prediction"):
            st.error(PREDICTION_ERROR)
            st.info(result["message"])
            if result["unknown"]:
                st.write("Not recognized:", ", ".join(result["unknown"]))
            if result["suggestions"]:
                st.write("Suggestions:", ", ".join(display_names.get(item, item) for item in result["suggestions"]))
        else:
            if result["symptoms_only"]:
                st.info("Low-information result: add vitals/duration for a better estimate")
            if result["training_pattern_support"] < 5:
                st.warning(
                    "The original mock training data has few exact matches for these symptoms. "
                    "Treat these scores as uncertain."
                )
            for item in result["predictions"]:
                st.markdown(
                    f"**{item['condition']}** — {item['confidence']:.1%} model score"
                )
                st.progress(max(0.0, min(1.0, item["confidence"])))
            st.write("Recognized:", ", ".join(display_names[item] for item in result["symptoms"]))
            if result["unknown"]:
                st.write("Not recognized:", ", ".join(result["unknown"]))
            if result["defaulted_fields"]:
                st.caption(
                    "Assumed cleaned-dataset defaults for: "
                    + ", ".join(result["defaulted_fields"]).replace("_", " ")
                    + "."
                )
            if st.button("Save result"):
                st.session_state.saved_results.append(
                    {
                        "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
                        "symptoms": result["symptoms"],
                        "predictions": result["predictions"],
                    }
                )
                st.success("Saved for this Streamlit session.")
        if submitted:
            # A new marker lets Streamlit run the same script on repeated submits.
            st.html(
                f'<span hidden data-submission="{monotonic_ns()}"></span>{SCROLL_TO_RESULTS}',
                unsafe_allow_javascript=True,
            )

    if st.session_state.saved_results:
        with st.expander(f"Saved results ({len(st.session_state.saved_results)})"):
            for item in reversed(st.session_state.saved_results):
                top = item["predictions"][0]
                st.write(
                    f"{item['saved_at']} · {', '.join(item['symptoms'])} · "
                    f"{top['condition']} ({top['confidence']:.1%})"
                )


if __name__ == "__main__":
    main()
