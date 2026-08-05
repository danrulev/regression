#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.linear_model import ElasticNet
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import RobustScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_predict, GridSearchCV
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

SCRIPT_DIR = Path(__file__).parent.absolute()
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.data_loader import load_training_data_raw, TARGET_UNITS
from utils.model_export import export_ridge_model_for_go

def get_quality_label(r2: float) -> str:
    if r2 > 0.85: return "✅ Отлично"
    elif r2 > 0.70: return "✅ Хорошо"
    elif r2 > 0.50: return "⚠️ Удовл."
    else: return "❌ Низкое"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=str, default=str(PROJECT_ROOT / 'export' / 'training_data.csv'))
    parser.add_argument('--output', type=str, default=str(PROJECT_ROOT / 'export' / 'model_ridge.json'))
    parser.add_argument('--no-validate', action='store_true')
    parser.add_argument('--features', type=str, help='Comma-separated feature list')
    parser.add_argument('--targets', type=str, help='Comma-separated target list')
    args = parser.parse_args()
    
    print(f"🚀 Starting ElasticNet training (Robust to outliers)")
    feature_order = args.features.split(',') if args.features else None
    target_order = args.targets.split(',') if args.targets else None
    
    X_raw, y, feature_order, target_order = load_training_data_raw(args.input, feature_order, target_order)
    
    if feature_order != sorted(feature_order):
        feature_order = sorted(feature_order)
        X_raw = X_raw[feature_order]
        
    # RobustScaler использует медиану и IQR, что спасает от выбросов в лабораторных данных
    pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', RobustScaler()), 
        ('model', MultiOutputRegressor(ElasticNet(random_state=42, max_iter=2000)))
    ])
    
    # Подбор alpha и l1_ratio
    print("\n🔍 Running GridSearchCV for ElasticNet...")
    param_grid = {
        'model__estimator__alpha': [0.001, 0.01, 0.1, 0.5, 1.0, 5.0],
        'model__estimator__l1_ratio': [0.1, 0.5, 0.9] # 0.9 ближе к Lasso (отсекает лишнее)
    }
    grid_search = GridSearchCV(pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1, error_score='raise')
    grid_search.fit(X_raw, y)
    print(f"   ✅ Best Params: {grid_search.best_params_}")
    
    best_model = grid_search.best_estimator_
    
    if not args.no_validate:
        n_splits = 5
        print(f"\n🔍 Running HONEST {n_splits}-fold CV...")
        y_pred_cv = cross_val_predict(best_model, X_raw, y, cv=n_splits)
        
        print("\n📏 Honest CV Metrics:")
        print("-" * 90)
        for i, target in enumerate(target_order):
            y_t = y.iloc[:, i].values
            y_p = y_pred_cv[:, i]
            mask = ~(np.isnan(y_t) | np.isnan(y_p))
            if mask.sum() == 0: continue
            r2 = r2_score(y_t[mask], y_p[mask])
            mae = mean_absolute_error(y_t[mask], y_p[mask])
            rmse = np.sqrt(mean_squared_error(y_t[mask], y_p[mask]))
            print(f"   {target:35s} | R²={r2:.4f} | MAE={mae:.4f} {TARGET_UNITS.get(target, '')} | {get_quality_label(r2)}")
        print("-" * 90)

    print("\n🎓 Training FINAL model on ALL data...")
    best_model.fit(X_raw, y)
    
    scaler = best_model.named_steps['scaler']
    norm_params = {}
    for i, fname in enumerate(feature_order):
        norm_params[fname] = {
            "mean": float(scaler.center_[i]),
            "std": float(scaler.scale_[i]),
            "method": "robust" # ВАЖНО: В Go коде инференса нужно использовать медиану и IQR вместо mean/std!
        }
        
    print(f"\n💾 Exporting model to {args.output}...")
    export_ridge_model_for_go(
        model=best_model.named_steps['model'],
        feature_order=feature_order,
        target_order=target_order,
        norm_params=norm_params,
        output_path=args.output
    )
    print("✅ TRAINING COMPLETE")

if __name__ == '__main__':
    sys.exit(main())