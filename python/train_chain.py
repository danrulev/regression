#!/usr/bin/env python3
"""
train_chain.py — Регрессия с RegressorChain.
Учитывает связи между таргетами для резкого повышения точности.
ИСПРАВЛЕНО: order теперь использует индексы, base_estimator → estimator
"""
import argparse
import sys
import json
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.linear_model import ElasticNet
from sklearn.multioutput import RegressorChain
from sklearn.preprocessing import RobustScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_predict, GridSearchCV
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

SCRIPT_DIR = Path(__file__).parent.absolute()
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.data_loader import load_training_data_raw, TARGET_UNITS


def get_quality_label(r2: float) -> str:
    if r2 > 0.85: return "✅ Отлично"
    elif r2 > 0.70: return "✅ Хорошо"
    elif r2 > 0.50: return "⚠️ Удовл."
    else: return "❌ Низкое"


def main():
    parser = argparse.ArgumentParser(description='RegressorChain training')
    parser.add_argument('--input', type=str, default=str(PROJECT_ROOT / 'export' / 'training_data.csv'))
    parser.add_argument('--output', type=str, default=str(PROJECT_ROOT / 'export' / 'model_chain.json'))
    parser.add_argument('--no-validate', action='store_true')
    args = parser.parse_args()
    
    print("🚀 Starting RegressorChain training")
    
    X_raw, y, feature_order, target_order = load_training_data_raw(args.input)
    if feature_order != sorted(feature_order):
        feature_order = sorted(feature_order)
        X_raw = X_raw[feature_order]
    
    # =========================================================================
    # ИСПРАВЛЕНИЕ 1: order должен быть списком ИНДЕКСОВ, а не строк
    # =========================================================================
    # Создаём маппинг: имя_таргета → его индекс в y
    target_to_idx = {t: i for i, t in enumerate(target_order)}
    
    # Оптимальный порядок (по возрастанию сложности предсказания)
    optimal_order_names = ['water_resistance', 'rut_depth_mm', 'max_density', 'bulk_density']
    
    # Проверяем, что все таргеты есть в данных
    missing = [t for t in optimal_order_names if t not in target_to_idx]
    if missing:
        print(f"⚠️  Targets not found: {missing}, falling back to natural order")
        optimal_order_names = list(target_order)
    
    # Получаем индексы в том порядке, в котором будем обучать
    optimal_order_indices = [target_to_idx[t] for t in optimal_order_names]
    
    # Переупорядочиваем y (это важно для извлечения результатов в правильном порядке)
    y_ordered = y.iloc[:, optimal_order_indices]
    
    print(f"\n📋 Chain order (names): {optimal_order_names}")
    print(f"📋 Chain order (indices): {optimal_order_indices}")
    print("   (Каждая модель использует предсказания предыдущих как признаки)")
    
    # =========================================================================
    # Pipeline с RobustScaler (устойчивость к выбросам)
    # =========================================================================
    base_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', RobustScaler()),
        ('model', ElasticNet(random_state=42, max_iter=5000))
    ])
    
    # ИСПРАВЛЕНИЕ 2: base_estimator → estimator
    # order принимает список ИНДЕКСОВ
    chain = RegressorChain(
        estimator=base_pipeline,  # ← ИСПРАВЛЕНО: было base_estimator
        order=optimal_order_indices,  # ← список индексов
        cv=5
    )
    
    # GridSearch для подбора гиперпараметров
    # ИСПРАВЛЕНИЕ 3: параметры теперь через estimator, а не base_estimator
    print("\n🔍 Running GridSearchCV for ElasticNet parameters...")
    param_grid = {
        'estimator__model__alpha': [0.01, 0.1, 0.5, 1.0, 5.0],  # ← ИСПРАВЛЕНО
        'estimator__model__l1_ratio': [0.1, 0.5, 0.9]           # ← ИСПРАВЛЕНО
    }
    
    grid_search = GridSearchCV(
        chain, 
        param_grid, 
        cv=3, 
        scoring='r2', 
        n_jobs=-1,
        error_score='raise'  # ← добавлено для отладки
    )
    grid_search.fit(X_raw, y_ordered)
    
    print(f"   ✅ Best Params: {grid_search.best_params_}")
    best_chain = grid_search.best_estimator_
    
    # =========================================================================
    # Honest CV — проверяем качество цепочки
    # =========================================================================
    if not args.no_validate:
        print(f"\n🔍 Running HONEST 5-fold CV with RegressorChain...")
        y_pred_cv = cross_val_predict(best_chain, X_raw, y_ordered, cv=5)
        
        print("\n📏 Honest CV Metrics:")
        print("-" * 90)
        for i, target in enumerate(optimal_order_names):
            y_t = y_ordered.iloc[:, i].values
            y_p = y_pred_cv[:, i]
            mask = ~(np.isnan(y_t) | np.isnan(y_p))
            if mask.sum() == 0: continue
            r2 = r2_score(y_t[mask], y_p[mask])
            mae = mean_absolute_error(y_t[mask], y_p[mask])
            rmse = np.sqrt(mean_squared_error(y_t[mask], y_p[mask]))
            unit = TARGET_UNITS.get(target, '')
            print(f"   {target:35s} | R²={r2:.4f} | MAE={mae:.4f} {unit} | RMSE={rmse:.4f} {unit} | {get_quality_label(r2)}")
        print("-" * 90)
    
    # =========================================================================
    # Финальное обучение
    # =========================================================================
    print("\n🎓 Training FINAL model on ALL data...")
    best_chain.fit(X_raw, y_ordered)
    
    # =========================================================================
    # Экспорт для Go — ОСОБЕННОСТЬ RegressorChain
    # =========================================================================
    print(f"\n💾 Exporting model to {args.output}...")
    
    print("⚠️  ВАЖНО: RegressorChain требует специального инференса в Go.")
    print("   Каждая модель использует предсказания предыдущих как признаки.")
    
    # Экспортируем каждую модель в цепочке отдельно
    chain_data = {
        'chain_order': optimal_order_names,
        'chain_order_indices': optimal_order_indices,
        'feature_order': feature_order,
        'models': []
    }
    
    # best_chain.estimators_ содержит обученные базовые пайплайны
    for i, (target, estimator) in enumerate(zip(optimal_order_names, best_chain.estimators_)):
        # Финальный пайплайн каждой модели
        final_pipeline = estimator
        scaler = final_pipeline.named_steps['scaler']
        model = final_pipeline.named_steps['model']
        
        # Признаки для i-й модели = X + предсказания предыдущих моделей
        # i-я модель получает все предсказания моделей с индексами 0..i-1
        if i == 0:
            features_for_model = list(feature_order)
        else:
            # Имена предыдущих таргетов в порядке цепочки
            previous_targets = optimal_order_names[:i]
            features_for_model = list(feature_order) + previous_targets
        
        # Параметры нормализации (RobustScaler)
        norm_params = {}
        for j, fname in enumerate(features_for_model):
            norm_params[fname] = {
                "mean": float(scaler.center_[j]),    # для RobustScaler это медиана
                "std": float(scaler.scale_[j]),      # это IQR (interquartile range)
                "method": "robust"
            }
        
        chain_data['models'].append({
            'target': target,
            'chain_position': i,
            'features': features_for_model,
            'norm_params': norm_params,
            'coef': model.coef_.tolist(),
            'intercept': float(model.intercept_)
        })
    
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(chain_data, f, indent=2, ensure_ascii=False)
    
    print(f"   ✅ Saved {len(chain_data['models'])} chained models to {args.output}")
    print(f"   Chain order: {optimal_order_names}")
    print("\n✅ TRAINING COMPLETE")


if __name__ == '__main__':
    sys.exit(main())