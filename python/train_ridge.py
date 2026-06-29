#!/usr/bin/env python3
"""
train_ridge.py — Обучение Ridge модели.

Алгоритм:
1. Загрузка СЫРЫХ данных из CSV (сгенерированного Go).
2. Вычисление Mean/Std для каждого признака (Z-Score параметры).
3. Нормализация данных X с использованием этих параметров.
4. Обучение MultiOutputRegressor(Ridge).
5. Экспорт модели и параметров нормализации в JSON для Go.

Запуск:
python python/train_ridge.py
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

# 🔧 Автоматическое определение путей
SCRIPT_DIR = Path(__file__).parent.absolute()
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.data_loader import load_training_data_raw
from utils.validation import evaluate_model_cv, print_validation_report
from utils.model_export import export_ridge_model_for_go
from utils.data_loader import PHYSICAL_BOUNDS


def main():
    parser = argparse.ArgumentParser(description='Train Ridge model')
    parser.add_argument('--input', type=str, default=str(PROJECT_ROOT / 'export' / 'training_data.csv'))
    parser.add_argument('--output', type=str, default=str(PROJECT_ROOT / 'export' / 'model_ridge.json'))
    parser.add_argument('--alpha', type=float, default=1.0, help='Ridge regularization strength')
    parser.add_argument('--no-validate', action='store_true', help='Skip cross-validation')
    parser.add_argument('--features', type=str, help='Comma-separated list of feature columns (optional)')
    parser.add_argument('--targets', type=str, help='Comma-separated list of target columns (optional)')
    
    args = parser.parse_args()
    
    print(f"🚀 Starting Ridge training (alpha={args.alpha})")
    print(f"📥 Data: {args.input}")
    print(f"📤 Output: {args.output}")
    
    # Парсим списки колонок если переданы
    feature_order = args.features.split(',') if args.features else None
    target_order = args.targets.split(',') if args.targets else None
    
    # 1. Загрузка СЫРЫХ данных
    print("\n📦 Loading RAW data...")
    try:
        X_raw, y, feature_order, target_order = load_training_data_raw(
            args.input, feature_order, target_order
        )
        print(f"   ✓ Loaded {len(X_raw)} samples")
        print(f"   ✓ Features ({len(feature_order)}): {feature_order}")
        print(f"   ✓ Targets ({len(target_order)}): {target_order}")
    except FileNotFoundError as e:
        print(f"❌ Error: {e}")
        return 1
    except ValueError as e:
        print(f"❌ Error: {e}")
        return 1
        
    if len(X_raw) < 10:
        print(f"⚠️  Warning: Very small dataset ({len(X_raw)} samples). Results may be unstable.")
        
    # 2. Вычисление параметров нормализации (Z-Score)
    # Мы считаем статистику по СЫРЫМ данным, чтобы сохранить эти параметры для Go-инференса.
    print("\n📊 Computing Z-score normalization parameters...")
    norm_params = {}
    X_norm_data = np.zeros_like(X_raw.values, dtype=float)
    
    for i, fname in enumerate(feature_order):
        col = X_raw[fname].values
        # Убираем NaN для расчёта статистик (если вдруг попались)
        valid_vals = col[~np.isnan(col)]
        
        if len(valid_vals) == 0:
            mean_val, std_val = 0.0, 1.0
        elif len(valid_vals) == 1:
            mean_val, std_val = valid_vals[0], 1.0
        else:
            mean_val = float(np.mean(valid_vals))
            # ddof=1 для несмещенной оценки (как в Go calcZScoreParams)
            std_val = float(np.std(valid_vals, ddof=1))
            if std_val < 1e-10:
                std_val = 1.0  # Защита от деления на ноль
        
        # Сохраняем параметры для экспорта в JSON
        norm_params[fname] = {
            "mean": mean_val, 
            "std": std_val, 
            "method": "zscore"
        }
        
        # Нормализуем колонку для обучения
        for j, val in enumerate(col):
            if np.isnan(val):
                X_norm_data[j, i] = 0.0  # Заменяем NaN на 0 после нормализации (или можно mean)
            elif std_val > 1e-10:
                X_norm_data[j, i] = (val - mean_val) / std_val
            else:
                X_norm_data[j, i] = val
    
    X_norm = pd.DataFrame(X_norm_data, columns=feature_order)
    print("   ✓ Computed normalization parameters for all features")
    
    # 3. Создание и обучение модели
    print(f"\n🔧 Creating Ridge model (alpha={args.alpha})...")
    base_model = Ridge(alpha=args.alpha, random_state=42, fit_intercept=True)
    model = MultiOutputRegressor(base_model)
    model.fit(X_norm, y)
    print("   ✓ Training complete")
    
    # 4. Валидация
        # 4. Валидация
    if not args.no_validate:
        print("\n🔍 Running 5-fold cross-validation...")
        cv_results = evaluate_model_cv(model, X_norm, y, target_order, n_splits=5)
        print_validation_report(cv_results)
        
        # Дополнительные метрики на кросс-валидации
        print("\n📏 Additional metrics (CV predictions):")
        y_pred_cv = cross_val_predict(model, X_norm, y, cv=5)
        for i, target in enumerate(target_order):
            y_true = y.iloc[:, i].values
            y_pred = y_pred_cv[:, i]
            rmse = np.sqrt(mean_squared_error(y_true, y_pred))
            mae = mean_absolute_error(y_true, y_pred)
            r2 = r2_score(y_true, y_pred)
            
            # 🔧 Проверка границ
            bounds_info = ""
            if target in PHYSICAL_BOUNDS:
                low, high = PHYSICAL_BOUNDS[target]
                in_bounds = np.sum((y_pred >= low) & (y_pred <= high))
                bounds_info = f", in_bounds={in_bounds/len(y_pred)*100:.1f}%"
            
            print(f"   {target:<20s}: RMSE={rmse:.4f}, MAE={mae:.4f}, "
                  f"R²={r2:.4f}{bounds_info}")
    else:
        print("\n⏭️  Skipping cross-validation (--no-validate)")
        # Быстрая оценка на тренировочных данных
        y_pred_train = model.predict(X_norm)
        for i, target in enumerate(target_order):
            r2 = r2_score(y.iloc[:, i].values, y_pred_train[:, i])
            print(f"   {target} (train R²): {r2:.4f}")
        
    # 5. Экспорт модели
    print(f"\n💾 Exporting model to {args.output}...")
    export_ridge_model_for_go(model, feature_order, target_order, norm_params, args.output)
    
        # 6. Итоговый отчёт
    print("\n" + "✨"*40)
    print("✅ RIDGE TRAINING COMPLETE")
    print("✨"*40)
    print(f"📊 Model: Ridge (alpha={args.alpha})")
    print(f"📈 Features: {len(feature_order)}")
    print(f"🎯 Targets: {len(target_order)} (ГОСТ Р 58406.2-2020)")
    print(f"💾 Saved: {args.output}")
    
    # 🔧 Статистика по таргетам
    print(f"\n📋 Target Summary:")
    for t in target_order:
        bounds = PHYSICAL_BOUNDS.get(t, ('—', '—'))
        print(f"   {t:<20s}: range [{bounds[0]}, {bounds[1]}]")
    
    print(f"\n🔧 To use in Go:")
    print(f"   model, err := LoadPredictionModel(\"{args.output}\", repo)")
    print(f"   predictions, err := model.Predict(ctx, request, debug)")
    print("✨"*40 + "\n")
    
    return 0


if __name__ == '__main__':
    sys.exit(main())