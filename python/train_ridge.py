#!/usr/bin/env python3
"""
train_ridge.py — Обучение Ridge модели с автоматической нормализацией.
Запуск: python python/train_ridge.py --input export/training_data.csv --output export/model_ridge.json
"""
import argparse
import sys
import json
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import cross_val_predict

SCRIPT_DIR = Path(__file__).parent.absolute()
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.data_loader import load_training_data_raw
from utils.validation import evaluate_model_cv, print_validation_report
from utils.model_export import export_ridge_model_for_go

def main():
    parser = argparse.ArgumentParser(description='Train Ridge model')
    parser.add_argument('--input', type=str, default=str(PROJECT_ROOT / 'export' / 'training_data.csv'))
    parser.add_argument('--output', type=str, default=str(PROJECT_ROOT / 'export' / 'model_ridge.json'))
    parser.add_argument('--alpha', type=float, default=1.0, help='Ridge regularization strength')
    parser.add_argument('--no-validate', action='store_true', help='Skip cross-validation')
    parser.add_argument('--features', type=str, help='Comma-separated feature columns')
    parser.add_argument('--targets', type=str, help='Comma-separated target columns')
    args = parser.parse_args()
    
    print(f"🚀 Starting Ridge training (alpha={args.alpha})")
    print(f"📥 Data: {args.input}")
    print(f"📤 Output: {args.output}")
    
    feature_order = args.features.split(',') if args.features else None
    target_order = args.targets.split(',') if args.targets else None
    
    # 1. Загрузка данных
    print("\n📦 Loading RAW data...")
    try:
        X_raw, y, feature_order, target_order = load_training_data_raw(
            args.input, feature_order, target_order
        )
        print(f"   ✓ Loaded {len(X_raw)} samples | {len(feature_order)} features | {len(target_order)} targets")
    except Exception as e:
        print(f"❌ Error: {e}")
        return 1
        
    if len(X_raw) < 5:
        print(f"⚠️  Warning: Very small dataset ({len(X_raw)} samples). CV may be unstable.")
        
    # 2. Нормализация (Z-Score)
    print("\n📊 Computing Z-score normalization...")
    norm_params = {}
    X_norm = X_raw.copy()
    
    for fname in feature_order:
        col = X_raw[fname].values
        valid = col[~np.isnan(col)]
        
        mean_val = float(np.mean(valid)) if len(valid) > 0 else 0.0
        std_val = float(np.std(valid, ddof=1)) if len(valid) > 1 else 1.0
        if std_val < 1e-10:
            std_val = 1.0
            
        norm_params[fname] = {"mean": mean_val, "std": std_val, "method": "zscore"}
        
        # Безопасная нормализация
        mask = ~np.isnan(col)
        X_norm.loc[mask, fname] = (col[mask] - mean_val) / std_val
        X_norm.loc[~mask, fname] = 0.0
        
    print("   ✓ Normalization complete")
    
    # 3. Обучение
    print(f"\n🔧 Creating Ridge model...")
    model = MultiOutputRegressor(Ridge(alpha=args.alpha, random_state=42, fit_intercept=True))
    model.fit(X_norm, y)
    print("   ✓ Training complete")
    
    # 4. Валидация
    if not args.no_validate:
        print("\n🔍 Running 5-fold CV...")
        cv_results = evaluate_model_cv(model, X_norm, y, target_order, n_splits=min(5, len(X_raw)))
        print_validation_report(cv_results)
        
        y_pred_cv = cross_val_predict(model, X_norm, y, cv=min(5, len(X_raw)))
        for i, target in enumerate(target_order):
            rmse = np.sqrt(mean_squared_error(y.iloc[:, i], y_pred_cv[:, i]))
            r2 = r2_score(y.iloc[:, i], y_pred_cv[:, i])
            print(f"   {target}: RMSE={rmse:.4f}, R²={r2:.4f}")
    else:
        y_pred = model.predict(X_norm)
        for i, target in enumerate(target_order):
            r2 = r2_score(y.iloc[:, i], y_pred[:, i])
            print(f"   {target} (train R²): {r2:.4f}")
            
    # 5. Экспорт
    print(f"\n💾 Exporting model...")
    export_ridge_model_for_go(model, feature_order, target_order, norm_params, args.output)
    print("✅ RIDGE TRAINING COMPLETE")
    return 0

if __name__ == '__main__':
    sys.exit(main())