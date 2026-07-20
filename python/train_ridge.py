#!/usr/bin/env python3
"""
train_ridge.py — Обучение Ridge модели с ЧЕСТНОЙ кросс-валидацией.
Адаптировано под 7 таргетов и 10+ признаков гранулометрии.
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
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

SCRIPT_DIR = Path(__file__).parent.absolute()
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.data_loader import load_training_data_raw, TARGET_UNITS
from utils.model_export import export_ridge_model_for_go


def get_quality_label(r2: float) -> str:
    """Возвращает качественную оценку для R² с учетом разнородности 7 таргетов."""
    if r2 > 0.85:
        return "✅ Отлично"
    elif r2 > 0.70:
        return "✅ Хорошо"
    elif r2 > 0.50:
        return "⚠️ Удовл."
    else:
        return "❌ Низкое"


def main():
    parser = argparse.ArgumentParser(description='Train Ridge model (Honest CV, 7 targets)')
    parser.add_argument('--input', type=str, default=str(PROJECT_ROOT / 'export' / 'training_data.csv'))
    parser.add_argument('--output', type=str, default=str(PROJECT_ROOT / 'export' / 'model_ridge.json'))
    parser.add_argument('--alpha', type=float, default=2.0, 
                        help='Ridge regularization strength (default: 2.0 for 7 diverse targets)')
    parser.add_argument('--no-validate', action='store_true')
    parser.add_argument('--features', type=str, help='Comma-separated feature list')
    parser.add_argument('--targets', type=str, help='Comma-separated target list')
    
    args = parser.parse_args()
    
    print(f"🚀 Starting Ridge training (alpha={args.alpha})")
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
        
    # Замена NaN на 0 (совместимо с логикой Go-сервиса)
    nan_count = X_raw.isna().sum().sum()
    if nan_count > 0:
        print(f"   ⚠️  Found {nan_count} NaN values. Replacing with 0.0")
        X_raw = X_raw.fillna(0.0)
        
    # =========================================================================
    # 2. Создание Pipeline для честной CV
    # =========================================================================
    from sklearn.impute import SimpleImputer

    # В train_ridge.py, раздел 2. Создание Pipeline
    pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')), # <-- ДОБАВЛЕНО: честная импутация
        ('scaler', StandardScaler()),
        ('model', MultiOutputRegressor(Ridge(alpha=args.alpha, random_state=42)))
    ])
    
    # =========================================================================
    # 3. Честная кросс-валидация (нормализация ВНУТРИ фолдов)
    # =========================================================================
    cv_results = {}
    if not args.no_validate:
        n_splits = min(5, max(2, len(X_raw) - 1))
        print(f"\n🔍 Running HONEST {n_splits}-fold CV (Pipeline-based)...")
        
        y_pred_cv = cross_val_predict(pipeline, X_raw, y, cv=n_splits)
        
        print("\n📏 Honest CV Metrics:")
        print("-" * 80)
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
        print("-" * 80)
        
        # Предупреждения при низком качестве
        print("\n⚠️  Recommendations for low R² targets:")
        for target, metrics in cv_results.items():
            if metrics['r2'] < 0.5:
                unit = TARGET_UNITS.get(target, '')
                print(f"   • {target} (R²={metrics['r2']:.3f}):")
                print(f"     - Increase --alpha (try 5.0, 10.0)")
                print(f"     - Collect more training data")
                print(f"     - Consider non-linear model (GBR/RF) for this specific target")
    else:
        print("\n⏭️  Skipping validation (--no-validate)")
        
    # =========================================================================
    # 4. Финальное обучение на ВСЕЙ выборке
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
    # 5. Экспорт для Go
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