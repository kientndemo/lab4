"""Prediction and Concept Drift Demo

Demonstrates tracking of both Prediction Drift (changes in model outputs) and 
Concept/Target Drift (changes in the actual ground truth distribution).

In modern Evidently, Prediction Drift and Target Drift can be evaluated
by applying DataDrift tests directly on the 'prediction' and 'target' columns.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import joblib
from evidently import Report
from evidently.presets import DataDriftPreset

from src.data import load_raw
from src.features import add_features

OUT = "monitoring/target_drift_report.html"

def main(model_path: str = "model.joblib"):
    df = load_raw()
    
    # Generate predictions
    X = add_features(df.drop(columns=["species"]))
    model = joblib.load(model_path)
    
    df["prediction"] = model.predict(X)
    df["target"] = df["species"]
    
    # We only need the target and prediction columns to evaluate target/prediction drift
    drift_df = df[["target", "prediction"]]
    
    reference = drift_df.sample(frac=0.5, random_state=1).copy()
    current = drift_df.drop(reference.index).copy()
    
    # --- Inject Drift ---
    # 1. Prediction Drift: Shift predictions in current data
    # (e.g. simulating the model suddenly predicting class 2 more frequently)
    current.loc[current["prediction"] == 1, "prediction"] = 2
    
    # 2. Concept/Target Drift: Shift the actual ground truth
    # (e.g. actual distribution of classes changed in the real world)
    current.loc[current["target"] == 0, "target"] = 1
    
    # Run DataDriftPreset on just the target and prediction columns
    report = Report(metrics=[DataDriftPreset()])
    snapshot = report.run(reference_data=reference, current_data=current)
    snapshot.save_html(OUT)
    print("Saved prediction and concept drift report to", OUT)

    # --- short console summary ---
    metrics = snapshot.dict().get("metrics", [])
    per_column = []
    
    for m in metrics:
        name = m.get("metric", "")
        # evidently 0.7 uses 'ValueDrift' inside DataDriftPreset
        if name.startswith("ValueDrift"):
            per_column.append((m["result"]["column_name"], m["result"]["drift_score"]))
            
    # For evidently < 0.3 compatibility and our specific lab setup, we can also extract from dict
    # Wait, in drift_report.py it was: m.get("metric_name") and m["config"]["column"], m["value"]
    # Let's use the exact parsing logic from drift_report.py for consistency!
    
    metrics = snapshot.dict().get("metrics", [])
    per_column = []
    for m in metrics:
        name = m.get("metric_name", "")
        if name.startswith("ValueDrift"):
            per_column.append((m["config"]["column"], m["value"]))

    drift_detected = False
    print("\n--- Drift Summary ---")
    for column, p_value in per_column:
        if isinstance(p_value, (int, float)) and p_value < 0.05:
            flag = "DRIFT"
            drift_detected = True
        else:
            flag = "ok"
            
        col_display = "Concept/Target Drift" if column == "target" else "Prediction Drift"
        print(f"  {col_display:22s} p={p_value:.3f}  {flag}")

if __name__ == "__main__":
    main()
