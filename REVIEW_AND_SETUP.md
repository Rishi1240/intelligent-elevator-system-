# Revised elevator project — review build

## Start here (Windows PowerShell)
Extract into a NEW folder. Do not overwrite the original project. Open a terminal in the extracted project root.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
.\.venv\Scripts\python.exe -m pip install pytest matplotlib xgboost
.\.venv\Scripts\python.exe backend\train_lstm.py
.\.venv\Scripts\python.exe -m pytest -q test_review_regressions.py
.\.venv\Scripts\python.exe backend\app.py
```
In another terminal:
```powershell
cd frontend
npm.cmd ci
npm.cmd run dev
```
Open the URL printed by Vite. Training is mandatory for the revised predictor. The old 20-feature model and scaler are preserved but are not loaded by the revised app. New artifacts are calendar_lstm.keras and calendar_scaler.pkl. Until these are trained and loaded, the UI reports fallback and predictive positioning is disabled. Stop backend before retraining.

## Changes and rationale
- Calendar-only LSTM uses hour, minute, weekday from ten exactly spaced calendar frames. It predicts the existing five-minute-ahead congestion and floor targets. No invented queue history or fixed rush-hour outputs. It is a historical-pattern forecast, not a live congestion sensor; real requests still drive existing dispatch. Unusual events cannot be forecast from calendar alone. A future hybrid model could incorporate properly aligned live arrival history.
- Existing V2 data retained unchanged. It has evening upper-floor demand, morning lobby demand and lower afternoon demand. Targets represent a snapshot five minutes ahead, not cumulative arrivals over five minutes.
- Capacity defaults to actual configured car capacity (8 by default). Multiple idle cars may serve one floor or multiple floors; stationed and inbound cars count toward coverage. Fixed reserve removed, so all idle cars may be used when demand warrants. Actual passenger and emergency dispatch retain priority. Existing explicit capacity override still supported.
- Two confirmation cycles must be distinct predictions in the live app, not repeated reads of cached forecast. Invalid/missing model disables predictive positioning and clears safe predictive-only assignments.
- Floor colors use demand thresholds and red peak only at high congestion. Overall threshold uses unrounded forecast; display rounding can still show 55% just below threshold.
- Experiments train a separate model/scaler under results, not the deployed pair. Forecast splits are chronological with five-minute target purge at boundaries. Legacy scheduling experiment is disabled because it generated random estimated completed-passenger waits and used queue counts instead of actual LSTM forecasts. Do not use old scheduling metrics as evidence. A measured lifecycle benchmark remains to be implemented. No waiting-time improvement is claimed.
- Q-table and Q-learning algorithm retained; epsilon/exploration policy not tuned. The legacy helper `_apply_predictive_positioning` is retained for older tests; live controller uses `reevaluate_predictive_positioning`.

## Verification and limitations
Three new controller regression tests passed in the review environment (two cars for 15 demand, distinct prediction confirmation, multi-floor evening allocation, stationed capacity and emergency exclusion). Calendar integration test skipped because Flask is absent. TensorFlow is absent; no new model was trained, and no new accuracy values are claimed. Frontend build and full integration suite were not run. Some old tests assume capacity 4, reserve-one policy or synthetic feature history; they require updating to the new specification. Test the live dashboard at 09:00, 12:00, 14:30, 17:30 and 23:00 on weekdays, with and without requests. Verify forecasts and actual allocation logs; do not assume a preset guarantees threshold crossing. Synthetic data results do not establish real building performance. Default forecast geometry is ten floors; automatic predictive positioning is disabled for other floor counts.

The original README describes the earlier version; this document takes precedence for changed behavior. Existing source, original datasets and old model files are included for comparison. Generated reports, dependency folders, caches and redundant archives are omitted.
