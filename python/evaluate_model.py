#!/usr/bin/env python3
"""
evaluate_model.py — Честная оценка модели через Cross-Validation.

Использует ту же логику нормализации и предсказания, что и visualize_results,
но применяет sklearn.cross_val_predict для получения unbiased оценок.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import cross_val_predict
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# 🔧 Определение путей
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

def load_and_prepare_data(model_path: Path, data_path: Path):
    """Загружает модель и данные, возвращает готовые фреймы."""
    with open(model_path, 'r', encoding='utf-8') as f:
        model_data = json.load(f)
        
    df = pd.read_csv(data_path)
    
    feature_cols = [c for c in model_data['feature_order'] if c in df.columns]
    target_cols = model_data['target_order']
    
    X_raw = df[feature_cols].copy()
    y_true = df[target_cols].copy()
    
    return model_data, X_raw, y_true, feature_cols, target_cols

def recreate_sklearn_model(model_data: dict):
    """
    Воссоздает объект sklearn модели из JSON, чтобы использовать 
    встроенные методы CV.
    """
    model_type = model_data.get('model_type', 'Ridge')
    norm_params = model_data.get('norm_params', {})
    feature_order = model_data['feature_order']
    
    # 1. Создаем скалер
    # Важно: порядок признаков в скалере должен совпадать с feature_order
    means = [norm_params[f]['mean'] for f in feature_order]
    stds = [norm_params[f]['std'] for f in feature_order]
    
    scaler = StandardScaler()
    scaler.mean_ = np.array(means)
    scaler.scale_ = np.array(stds)
    scaler.n_features_in_ = len(feature_order)
    
    # 2. Создаем базовую модель
    if model_type == 'Ridge':
        # Alpha обычно сохраняется в модели или берется дефолтная
        # В вашем экспорте alpha может не быть явно, берем 1.0 как дефолт
        base_model = Ridge(alpha=1.0, random_state=42) 
        
        # Восстанавливаем коэффициенты вручную, так как fit перезапишет их
        # Но для cross_val_predict нам нужно, чтобы модель УМЕЛА обучаться.
        # Поэтому мы НЕ восстанавливаем веса для CV! 
        # CV сама обучит модель заново на фолдах.
        # Нам нужна просто "пустая" модель того же типа.
        
    elif model_type == 'DecisionTreeRegressor':
        # Для дерева параметры можно попытаться восстановить, 
        # но для честного CV мы тоже должны обучать новые деревья на фолдах.
        # Поэтому создаем пустое дерево с разумными параметрами.
        # Примечание: Если вы хотите оценить именно ЭТО конкретное дерево, 
        # то CV к нему неприменимо напрямую через sklearn pipeline без хаков.
        # Но обычно под "честной оценкой" понимают оценку алгоритма, а не конкретного экземпляра.
        base_model = DecisionTreeRegressor(random_state=42, max_depth=None)
        
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    # 3. Оборачиваем в MultiOutput если нужно (судя по target_order > 1)
    if len(model_data['target_order']) > 1:
        estimator = MultiOutputRegressor(base_model)
    else:
        estimator = base_model
        
    # 4. Создаем пайплайн: Скалинг -> Модель
    # Это гарантирует, что внутри каждого фолда CV нормализация считается 
    # только на train-части, что предотвращает data leakage.
    pipeline = Pipeline([
        ('scaler', scaler),
        ('model', estimator)
    ])
    
    return pipeline

def main():
    parser = argparse.ArgumentParser(description='Evaluate model with CV')
    parser.add_argument('--model', type=str, default=str(PROJECT_ROOT / 'export' / 'model_ridge.json'))
    parser.add_argument('--data', type=str, default=str(PROJECT_ROOT / 'export' / 'training_data.csv'))
    parser.add_argument('--n-splits', type=int, default=5)
    args = parser.parse_args()
    
    print(f"📥 Loading model: {args.model}")
    print(f"📊 Loading data: {args.data}")
    
    model_data, X_raw, y_true, feature_cols, target_cols = load_and_prepare_data(
        Path(args.model), Path(args.data)
    )
    
    print(f"🔧 Recreating Sklearn Pipeline for CV...")
    # Мы воссоздаем архитектуру, но веса будут обучены заново в процессе CV
    pipeline = recreate_sklearn_model(model_data)
    
    print(f"🔄 Running {args.n_splits}-fold Cross-Validation...")
    # cross_val_predict возвращает прогнозы для каждого элемента, 
    # сделанные моделью, которая этот элемент не видела
    y_pred_cv = cross_val_predict(pipeline, X_raw, y_true, cv=args.n_splits)
    
    # Вычисляем метрики
    print("\n📏 Honest Metrics (Cross-Validation):")
    print("-" * 60)
    
    results = {}
    
    for i, target in enumerate(target_cols):
        y_t = y_true[target].values
        y_p = y_pred_cv[:, i]
        
        # Обработка NaN в таргетах (если есть)
        mask = ~np.isnan(y_t) & ~np.isnan(y_p)
        if np.sum(mask) == 0:
            continue
            
        y_t_clean = y_t[mask]
        y_p_clean = y_p[mask]
        
        r2 = r2_score(y_t_clean, y_p_clean)
        mae = mean_absolute_error(y_t_clean, y_p_clean)
        rmse = np.sqrt(mean_squared_error(y_t_clean, y_p_clean))
        
        results[target] = {
            "R2": round(r2, 4),
            "MAE": round(mae, 4),
            "RMSE": round(rmse, 4),
            "Count": int(np.sum(mask))
        }
        
        print(f"{target:20s} | R²: {r2:.4f} | MAE: {mae:.4f} | RMSE: {rmse:.4f}")
        
    # Сохраняем результаты
    output_json = Path(args.model).parent / "cv_metrics.json"
    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
        
    print(f"\n✅ Metrics saved to: {output_json}")
    print("💡 Сравните эти цифры с теми, что на графиках.")
    print("   Если на графиках R² значительно выше — модель переобучена.")
    
    # 🔧 Проверка попадания прогнозов в физические границы
    print("\n📏 Physical bounds check:")
    print("-" * 60)
    from utils.data_loader import PHYSICAL_BOUNDS
    
    for i, target in enumerate(target_cols):
        y_t = y_true[target].values
        y_p = y_pred_cv[:, i]
        
        if target in PHYSICAL_BOUNDS:
            low, high = PHYSICAL_BOUNDS[target]
            mask_valid = ~np.isnan(y_t) & ~np.isnan(y_p)
            y_p_valid = y_p[mask_valid]
            in_bounds = np.sum((y_p_valid >= low) & (y_p_valid <= high))
            pct = in_bounds / len(y_p_valid) * 100 if len(y_p_valid) > 0 else 0
            print(f"   {target:20s}: {in_bounds}/{len(y_p_valid)} in [{low}, {high}] "
                  f"({pct:.1f}%)")
            
            # Добавляем в results
            results[target]["in_bounds_count"] = int(in_bounds)
            results[target]["in_bounds_pct"] = round(pct, 2)

if __name__ == '__main__':
    sys.exit(main())