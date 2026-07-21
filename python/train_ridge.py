#!/usr/bin/env python3
"""
train_ridge.py — Обучение Ridge модели с ЧЕСТНОЙ кросс-валидацией.
Включает импутацию внутри pipeline и подбор alpha.
"""
import argparse
import sys
import json
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler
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
    if r2 > 0.85:
        return "✅ Отлично"
    elif r2 > 0.70:
        return "✅ Хорошо"
    elif r2 > 0.50:
        return "⚠️ Удовл."
    else:
        return "❌ Низкое"


def main():
    parser = argparse.ArgumentParser(description='Train Ridge model (Honest CV, Physical Features)')
    parser.add_argument('--input', type=str, default=str(PROJECT_ROOT / 'export' / 'training_data.csv'))
    parser.add_argument('--output', type=str, default=str(PROJECT_ROOT / 'export' / 'model_ridge.json'))
    parser.add_argument('--alpha', type=float, default=None, 
                        help='Ridge alpha. If None, GridSearchCV will be used.')
    parser.add_argument('--no-validate', action='store_true')
    parser.add_argument('--features', type=str, help='Comma-separated feature list')
    parser.add_argument('--targets', type=str, help='Comma-separated target list')
    
    args = parser.parse_args()
    
    print(f"🚀 Starting Ridge training")
    print(f"📥 Data: {args.input}")
    
    feature_order = args.features.split(',') if args.features else None
    target_order = args.targets.split(',') if args.targets else None
    
    # =========================================================================
    # 1. Загрузка СЫРЫХ данных
    # =========================================================================
    try:
        X_raw, y, feature_order, target_order = load_training_data_raw(
            args.input, feature_order, target_order
        )
        print(f"   ✓ Loaded {len(X_raw)} samples")
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        return 1
        
    if len(X_raw) < 10:
        print(f"⚠️  Warning: Very small dataset ({len(X_raw)} samples)")
        
    # Синхронизация порядка признаков с Go (алфавитная сортировка)
    if feature_order != sorted(feature_order):
        print(f"   ⚠️  Sorting features alphabetically for Go compatibility...")
        feature_order = sorted(feature_order)
        X_raw = X_raw[feature_order]
        
    # =========================================================================
    # 2. Создание Pipeline
    # =========================================================================
    # Важно: Imputer должен быть внутри Pipeline, чтобы не было утечки данных при CV
    pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('model', MultiOutputRegressor(Ridge(random_state=42)))
    ])
    
    # =========================================================================
    # 3. Подбор гиперпараметров (Alpha)
    # =========================================================================
    best_alpha = args.alpha
    if best_alpha is None:
        print("\n🔍 Running GridSearchCV for optimal Alpha...")
        param_grid = {
            'model__estimator__alpha': [0.01, 0.1, 1.0, 5.0, 10.0, 50.0, 100.0]
        }
        # Используем 5-fold CV для подбора
        grid_search = GridSearchCV(pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1)
        grid_search.fit(X_raw, y)
        best_alpha = grid_search.best_params_['model__estimator__alpha']
        print(f"   ✅ Best Alpha found: {best_alpha}")
        
        # Обновляем пайплайн лучшим альфой
        pipeline.set_params(model__estimator__alpha=best_alpha)

    # =========================================================================
    # 4. Честная кросс-валидация с лучшим Alpha
    # =========================================================================
    cv_results = {}
    if not args.no_validate:
        n_splits = min(5, max(2, len(X_raw) - 1))
        print(f"\n🔍 Running HONEST {n_splits}-fold CV with Alpha={best_alpha}...")
        
        y_pred_cv = cross_val_predict(pipeline, X_raw, y, cv=n_splits)
        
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
            
            unit = TARGET_UNITS.get(target, '')
            quality = get_quality_label(r2)
            print(f"   {target:35s} | R²={r2:.4f} | MAE={mae:.4f} {unit} | RMSE={rmse:.4f} {unit} | {quality}")
            
            cv_results[target] = {'r2': r2, 'mae': mae, 'rmse': rmse}
        print("-" * 90)
        
        # Предупреждения
        low_r2_found = False
        for target, metrics in cv_results.items():
            if metrics['r2'] < 0.5:
                low_r2_found = True
                break
        
        if low_r2_found:
            print("\n⚠️  Some targets still have low R². Consider:")
            print("     - Adding more training data")
            print("     - Checking for data errors/outliers")
            print("     - Using non-linear models (Random Forest/GBR) for specific targets")
    else:
        print("\n⏭️  Skipping validation (--no-validate)")
        
    # =========================================================================
    # 5. Финальное обучение на ВСЕЙ выборке
    # =========================================================================
    print("\n🎓 Training FINAL model on ALL data...")
    pipeline.fit(X_raw, y)
    
    # Извлечение параметров нормализации ИЗ ОБУЧЕННОГО скалера
    scaler = pipeline.named_steps['scaler']
    norm_params = {}
    for i, fname in enumerate(feature_order):
        norm_params[fname] = {
            "mean": float(scaler.mean_[i]),
            "std": float(scaler.scale_[i]),
            "method": "zscore"
        }
        
    # =========================================================================
    # 6. Экспорт для Go
    # =========================================================================
    print(f"\n💾 Exporting model to {args.output}...")
    final_model = pipeline.named_steps['model']
    
    export_ridge_model_for_go(
        model=final_model,
        feature_order=feature_order,
        target_order=target_order,
        norm_params=norm_params,
        output_path=args.output
    )
    
    print("\n✅ TRAINING COMPLETE")
    print(f"   Features: {len(feature_order)} | Targets: {len(target_order)}")
    print(f"   Saved: {args.output}")
    return 0

if __name__ == '__main__':
    sys.exit(main())