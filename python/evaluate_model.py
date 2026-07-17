#!/usr/bin/env python3
"""
evaluate_model.py — Независимая честная оценка модели.
Использует ту же логику Pipeline, что и train_ridge.py.
Адаптировано для 7 таргетов.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

SCRIPT_DIR = Path(__file__).parent.absolute()
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.data_loader import load_training_data_raw, TARGET_UNITS


def main():
    parser = argparse.ArgumentParser(description='Evaluate model honestly (7 targets)')
    parser.add_argument('--data', type=str, default=str(PROJECT_ROOT / 'export' / 'training_data.csv'))
    parser.add_argument('--n-splits', type=int, default=5)
    parser.add_argument('--alpha', type=float, default=2.0,
                        help='Ridge regularization strength (default: 2.0)')
    args = parser.parse_args()
    
    print(f"📊 Loading data: {args.data}")
    X_raw, y, feature_order, target_order = load_training_data_raw(args.data)
    
    # Обработка NaN (как в обучении)
    X_raw = X_raw.fillna(0.0)
    if feature_order != sorted(feature_order):
        feature_order = sorted(feature_order)
        X_raw = X_raw[feature_order]
        
    # Создаем идентичный пайплайн
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('model', MultiOutputRegressor(Ridge(alpha=args.alpha, random_state=42)))
    ])
    
    print(f"🔄 Running {args.n_splits}-fold Honest CV...")
    y_pred_cv = cross_val_predict(pipeline, X_raw, y, cv=args.n_splits)
    
    print("\n📏 Independent Evaluation Results:")
    print("-" * 80)
    results = {}
    for i, target in enumerate(target_order):
        y_t = y.iloc[:, i].values
        y_p = y_pred_cv[:, i]
        mask = ~(np.isnan(y_t) | np.isnan(y_p))
        
        if mask.sum() == 0: continue
        
        r2 = r2_score(y_t[mask], y_p[mask])
        mae = mean_absolute_error(y_t[mask], y_p[mask])
        rmse = np.sqrt(mean_squared_error(y_t[mask], y_p[mask]))
        
        unit = TARGET_UNITS.get(target, '')
        print(f"{target:35s} | R²: {r2:.4f} | MAE: {mae:.4f} {unit} | RMSE: {rmse:.4f} {unit}")
        results[target] = {"R2": round(r2, 4), "MAE": round(mae, 4), "RMSE": round(rmse, 4)}
        
    output_json = Path(args.data).parent / "evaluation_metrics.json"
    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    print(f"\n✅ Saved to: {output_json}")

if __name__ == '__main__':
    sys.exit(main())