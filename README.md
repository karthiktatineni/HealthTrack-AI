# HealthTrack AI | Patient Symptom Checker

I built HealthTrack AI for the AidenAI build round. It’s a Streamlit app where someone can enter symptoms, see up to five ranked condition suggestions, and save a result for the current session. The model learns from a synthetic dataset, so the scores are for demonstration and have no clinical validation.

**Live deployment:** [https://healthtrack-ai-1ji3.onrender.com/](https://healthtrack-ai-1ji3.onrender.com/)

## Run the dashboard

All trained model artifacts (`artifacts/*.pkl` and `artifacts/metadata.json`) are committed in the repository, so you can clone and run the app directly without retraining.

Use Python 3.12+ with standard `venv`/`pip` or [uv](https://docs.astral.sh/uv/getting-started/installation/).

**Option A — Standard Python (`pip`):**

```powershell
python -m venv .venv-healthtrack
.\.venv-healthtrack\Scripts\python.exe -m pip install -r requirements.txt
.\.venv-healthtrack\Scripts\python.exe -m streamlit run main.py --server.port 8502
```

**Option B — `uv`:**

```powershell
uv venv --python 3.12 .venv-healthtrack
uv pip install --python .venv-healthtrack\Scripts\python.exe -r requirements.txt
.\.venv-healthtrack\Scripts\python.exe -m streamlit run main.py --server.port 8502
```

Open [http://localhost:8502](http://localhost:8502). If the port is busy, use another port, such as `8503`. If `.venv-healthtrack` already exists, skip creating it. On Linux/macOS, replace `.venv-healthtrack\Scripts\python.exe` with `.venv-healthtrack/bin/python`.

## Try it

1. Select a symptom from the dropdown or type one and press **Enter**. Typed phrases such as `dry cough and fever` work too.
2. Add any measurements you have, or leave the profile fields blank. The app shows which values it filled in.
3. Click **See condition scores** to go to the results. Try **fever** on its own to see how the app presents a result based on limited input.
4. Click **Save result**, then open **Saved results**. Saved results are available for the current browser session.

To check the validation, submit the form empty, try a term such as `qwertyzz`, or enter text for age. The app explains what needs to change before it can calculate scores.

### Example input and output

I entered `fever` and left the profile fields blank. The bundled model returned these rankings and the dashboard flagged the result as low information.

| Condition | Model score |
| --- | ---: |
| Dengue | 30.5% |
| Urinary Tract Infection | 17.8% |
| Asthma | 17.3% |
| COVID-19 | 7.3% |
| Influenza | 7.1% |

Submitting an empty form displays **Please enter at least one symptom**. If the app cannot produce scores, it displays **Unable to predict conditions at this time**. An unrecognized term also gets an explanation.

## Screenshots

### Symptom input form

![HealthTrack AI symptom input form](screenshots/01-symptom-form.png)

### Empty submission validation

![Empty form validation error](screenshots/02-empty-validation.png)

### Condition scores and session save

![Condition scores and saved result](screenshots/03-prediction-and-save.png)

### Unrecognized symptom handling

![Unrecognized symptom fallback](screenshots/04-unknown-symptom.png)

## How I trained and evaluated the model

I started with 3,000 mock records across 12 condition labels in [`data/symptom_dataset.csv`](data/symptom_dataset.csv). Each record has binary symptom flags, profile fields, and a condition label. I excluded patient IDs from the model inputs.

I used XGBoost, a classifier that combines decision trees. The fitted model scores all 12 labels and the dashboard shows the five highest scores.

1. I made a stratified split with seed 42 and set aside 600 original rows for the holdout. The other 2,400 rows were used for model selection and fitting.
2. I moved clipping, imputation, and scaling into the preprocessing pipeline. Imputation and scaling learn their values from the training rows for each fit.
3. I created single-symptom examples inside each training fold. For a symptom present in at least 25% of a condition's training rows, I sampled up to three source records, kept the label and measurements, and masked the other symptom flags. Validation and holdout rows stayed in their original form.
4. I compared seven classifier families with five-fold stratified cross-validation and selected the configuration with the highest macro F1. XGBoost won. I refit it on the full training split and its generated examples, then evaluated the saved configuration on the holdout.

The final fit used [186 generated rows](data/single_symptom_training.csv), including 18 with fever as the sole symptom. Each row carries the source record ID and condition label. The original CSV contains fever in 1,218 records and never as the sole symptom. The holdout has only six single-symptom records and none with fever alone, which limits what these results tell me about sparse inputs.

| Evaluation | Result |
| --- | ---: |
| Training cross-validation macro F1 | 0.9849 |
| Holdout accuracy | 98.0% |
| Holdout macro F1 | 0.9799 |

The exact configuration, split settings, defaults, and file hashes are in [`artifacts/metadata.json`](artifacts/metadata.json). I kept [`notebooks/train.ipynb`](notebooks/train.ipynb) as my original exploration. It shows my initial model comparison and predates the changes to preprocessing and model selection above. The dashboard uses the bundle from the corrected offline run. The tests replay that bundle's holdout evaluation. Full retraining requires recreating the documented steps.

## Design decisions

- I chose Streamlit so the form, results, and model inference could run in one Python process. [`main.py`](main.py) keeps parsing, validation, feature construction, and scoring in separate functions.
- I kept the profile fields optional. Blank numbers use medians from the cleaned original training split, and gender uses the most frequent category. The results show the defaults and flag combinations with few exact training matches.
- I used Streamlit session state to save results. The demo runs without a database, and restarting the session clears saved results.
- I shipped the fitted model with the app for a quick startup. The loader checks the artifact hashes and feature order before scoring.

## Tests

```powershell
.\.venv-healthtrack\Scripts\python.exe -m pytest -q
```

The project passed 22 tests on Python 3.12. The suite covers symptom parsing, invalid input, model errors, saving results, scoring every supported symptom on its own, artifact integrity, and replaying the holdout evaluation.

![Pytest 22 passing tests](screenshots/05-test-results.png)

## AI usage

OpenAI Codex (GPT-6.2 SOL) was used to help implement and refactor the Streamlit app and running intense testing of ML model and dashboard. 

The changes were checked by running the automated tests, exercising the saved model on symptom-only inputs, and verifying the model artifact hashes.