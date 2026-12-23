# Parkinson's UPDRS-I Predictor

Predicts a patient's UPDRS Part I score (non-motor symptoms: mood, cognition, sleep) from routine clinic scores, using XGBoost with monotonic constraints. Includes a Streamlit app with a 24-month projection and a PDF report.

![App predictor page](images/app_predictor.png)

> Research demo, not a medical device.

## Results

Evaluated on **538 visits from 50 patients the model never saw** during training.

| Version                                                          | RMSE     | R²        |
| ---------------------------------------------------------------- | -------- | --------- |
| Original (leaky, see below)                                      | 2.28     | 0.833     |
| **Current (patient-held-out)**                                   | **2.72** | **0.642** |
| Baseline: repeat the mean of the patient's last 3 UPDRS-I scores | 2.87     | n/a       |

![Predicted vs actual](images/pred_vs_actual.png)

### What changed, and why the score dropped

The first version scored R² 0.83, but that number was inflated by two kinds of leakage:

1. **Target leakage.** A rolling-average feature included the current visit's UPDRS-I, which is the value being predicted. It now uses only the patient's _previous_ visits.
2. **Patient leakage.** Rows were split randomly, so the same patient appeared in both training and test. The split and cross-validation are now grouped by patient (`GroupShuffleSplit`, `GroupKFold`).

Rolling features and missing-value filling were also moved to work within each patient instead of across the whole table. After the fixes, R² is 0.64, and that's the honest number.

## How it works

- **Data:** [AMP Parkinson's Disease Progression Prediction](https://www.kaggle.com/competitions/amp-parkinsons-disease-progression-prediction) clinical data (2,615 visits, 248 patients). Not included in this repo; download `train_clinical_data.csv` from Kaggle into the project folder to retrain.
- **Features:** visit month, UPDRS Parts II, III, and IV, their interactions, per-patient rolling means, and the mean of the patient's previous UPDRS-I scores.
- **Monotonic constraints:** worse Part II, III, or IV scores can never lower the prediction, which keeps the model clinically sensible.
- **Healthy baseline cohort:** 25 synthetic all-zero rows (weighted 3×, training only) so a symptom-free input predicts about 0.
- **Tuning:** grid search over depth, learning rate, trees, and sampling, with patient-grouped 5-fold CV.

## Run it

```bash
git clone https://github.com/PrabhavNair/Parkingsons_UPDRS1_Forecast.git
cd Parkingsons_UPDRS1_Forecast
python -m venv .venv
.venv\Scripts\Activate.ps1        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

To retrain: put `train_clinical_data.csv` in the folder and run `python train_updrs1_model.py`. Metrics go to `results.json` and the plot to `images/`.

## Limitations

- The model beats the carry-forward baseline by only about 5%. Most of the signal comes from a patient's own recent history.
- It underpredicts severe patients (actual scores above about 15), because there are few such examples.
- 520 visits have no Part IV score; they're left as missing, which XGBoost handles natively.
- The app holds the entered scores fixed across simulated months, so the projection mainly reflects the effect of time, not a full progression model.

## Also in this repo

- `train_updrs2_model.py`: UPDRS Part II regressor.
- `train_updrs3_classifier.py`: next-visit UPDRS Part III forecaster with patient-grouped evaluation.

## Next steps

- A true next-visit UPDRS-I forecaster.
- Add the protein and peptide data from the same dataset.
