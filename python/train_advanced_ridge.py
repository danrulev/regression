#!/usr/bin/env python3
"""
train_advanced_ridge.py — Продвинутая линейная регрессия.
Ключевые особенности:
1. Индивидуальная оптимизация alpha для КАЖДОГО таргета
2. Автоматическое удаление выбросов
3. Feature selection на основе корреляции
4. Вывод коэффициентов для научной статьи
"""
import argparse
import sys
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import RobustScaler, StandardScaler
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


def remove_outliers(X: pd.DataFrame, y: pd.DataFrame, targets: list) -> tuple:
    """Удаляет образцы с выбросами по методу IQR"""
    mask = pd.Series([True] * len(X), index=X.index)
    
    for target in targets:
        Q1 = y[target].quantile(0.25)
        Q3 = y[target].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        
        target_mask = (y[target] >= lower) & (y[target] <= upper)
        mask &= target_mask
    
    return X[mask], y[mask]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=str, default=str(PROJECT_ROOT / 'export' / 'training_data.csv'))
    parser.add_argument('--output', type=str, default=str(PROJECT_ROOT / 'export' / 'model_advanced.json'))
    parser.add_argument('--remove-outliers', action='store_true', help='Remove outliers before training')
    parser.add_argument('--correlation-threshold', type=float, default=0.05, 
                        help='Minimum |correlation| with target to keep feature')
    parser.add_argument('--robust', action='store_true', help='Use RobustScaler instead of StandardScaler')
    args = parser.parse_args()
    
    print("🚀 Starting Advanced Ridge training")
    
    X_raw, y, feature_order, target_order = load_training_data_raw(args.input)
    
    if feature_order != sorted(feature_order):
        feature_order = sorted(feature_order)
        X_raw = X_raw[feature_order]
    
    print(f"   📊 Initial: {len(X_raw)} samples, {len(feature_order)} features")
    
    # =========================================================================
    # 1. УДАЛЕНИЕ ВЫБРОСОВ (опционально)
    # =========================================================================
    if args.remove_outliers:
        print("\n🧹 Removing outliers...")
        X_clean, y_clean = remove_outliers(X_raw, y, target_order)
        print(f"   Removed {len(X_raw) - len(X_clean)} samples with outliers")
        print(f"   Remaining: {len(X_clean)} samples")
        X_raw, y = X_clean, y_clean
    
    # =========================================================================
    # 2. FEATURE SELECTION на основе корреляции
    # =========================================================================
    if args.correlation_threshold > 0:
        print(f"\n🔍 Feature selection (|correlation| >= {args.correlation_threshold})...")
        selected_features = []
        
        for feat in feature_order:
            # Проверяем корреляцию с ЛЮБЫМ таргетом
            max_corr = 0
            for target in target_order:
                corr = X_raw[feat].corr(y[target])
                if abs(corr) > max_corr:
                    max_corr = abs(corr)
            
            if max_corr >= args.correlation_threshold:
                selected_features.append(feat)
        
        if len(selected_features) < len(feature_order):
            print(f"   Removed {len(feature_order) - len(selected_features)} low-correlation features")
            print(f"   Remaining: {len(selected_features)} features")
            X_raw = X_raw[selected_features]
            feature_order = selected_features
        else:
            print("   All features have sufficient correlation")
    
    # =========================================================================
    # 3. ОБУЧЕНИЕ ОТДЕЛЬНОЙ МОДЕЛИ ДЛЯ КАЖДОГО ТАРГЕТА
    # =========================================================================
    print("\n" + "=" * 80)
    print("🎯 ОБУЧЕНИЕ ИНДИВИДУАЛЬНЫХ МОДЕЛЕЙ ДЛЯ КАЖДОГО ТАРГЕТА")
    print("=" * 80)
    
    scaler_class = RobustScaler if args.robust else StandardScaler
    
    cv_results = {}
    models = {}
    norm_params = {}
    coefficients = {}
    
    for target in target_order:
        print(f"\n{'─' * 80}")
        print(f"📊 Target: {target}")
        print(f"{'─' * 80}")
        
        y_target = y[target].values
        
        # Pipeline
        pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', scaler_class()),
            ('model', Ridge())
        ])
        
        # GridSearch для этого конкретного таргета
        param_grid = {'model__alpha': [0.001, 0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0]}
        grid_search = GridSearchCV(pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1)
        grid_search.fit(X_raw, y_target)
        
        best_alpha = grid_search.best_params_['model__alpha']
        print(f"   ✅ Best Alpha: {best_alpha}")
        
        # Финальная модель с лучшим alpha
        pipeline.set_params(model__alpha=best_alpha)
        
        # Honest CV
        y_pred_cv = cross_val_predict(pipeline, X_raw, y_target, cv=5)
        mask = ~(np.isnan(y_target) | np.isnan(y_pred_cv))
        
        r2 = r2_score(y_target[mask], y_pred_cv[mask])
        mae = mean_absolute_error(y_target[mask], y_pred_cv[mask])
        rmse = np.sqrt(mean_squared_error(y_target[mask], y_pred_cv[mask]))
        
        unit = TARGET_UNITS.get(target, '')
        quality = get_quality_label(r2)
        print(f"   R²={r2:.4f} | MAE={mae:.4f} {unit} | RMSE={rmse:.4f} {unit} | {quality}")
        
        cv_results[target] = {'r2': r2, 'mae': mae, 'rmse': rmse, 'alpha': best_alpha}
        
        # Обучаем финальную модель на всех данных
        pipeline.fit(X_raw, y_target)
        
        # Сохраняем модель
        models[target] = pipeline.named_steps['model']
        
        # Параметры нормализации
        scaler = pipeline.named_steps['scaler']
        if args.robust:
            norm_params[target] = {
                "center": float(scaler.center_[0]) if len(scaler.center_.shape) == 1 else scaler.center_.tolist(),
                "scale": float(scaler.scale_[0]) if len(scaler.scale_.shape) == 1 else scaler.scale_.tolist(),
                "method": "robust"
            }
        else:
            norm_params[target] = {
                "mean": float(scaler.mean_[0]) if len(scaler.mean_.shape) == 1 else scaler.mean_.tolist(),
                "std": float(scaler.scale_[0]) if len(scaler.scale_.shape) == 1 else scaler.scale_.tolist(),
                "method": "zscore"
            }
        
        # Коэффициенты для научной статьи
        coef = pipeline.named_steps['model'].coef_
        intercept = pipeline.named_steps['model'].intercept_
        
        coefficients[target] = {
            'intercept': float(intercept),
            'features': {}
        }
        
        # Сортируем признаки по абсолютному значению коэффициента
        coef_importance = sorted(
            zip(feature_order, coef),
            key=lambda x: abs(x[1]),
            reverse=True
        )
        
        print(f"\n   📈 Top-5 важных признаков (по |коэффициенту|):")
        for feat, c in coef_importance[:5]:
            coefficients[target]['features'][feat] = float(c)
            print(f"      {feat:30s} : {c:+.6f}")
    
    # =========================================================================
    # 4. СВОДНАЯ ТАБЛИЦА
    # =========================================================================
    print("\n" + "=" * 80)
    print("📊 СВОДНАЯ ТАБЛИЦА РЕЗУЛЬТАТОВ")
    print("=" * 80)
    print(f"{'Target':<35s} {'R²':>8s} {'MAE':>10s} {'RMSE':>10s} {'Alpha':>10s}")
    print("─" * 80)
    for target in target_order:
        metrics = cv_results[target]
        unit = TARGET_UNITS.get(target, '')
        print(f"{target:<35s} {metrics['r2']:>8.4f} {metrics['mae']:>8.4f} {metrics['rmse']:>8.4f} {metrics['alpha']:>10.3f}")
    
    # =========================================================================
    # 5. ЭКСПОРТ
    # =========================================================================
    print(f"\n💾 Exporting model to {args.output}...")
    
    import json
    model_data = {
        'feature_order': feature_order,
        'target_order': target_order,
        'models': {}
    }
    
    for target in target_order:
        model_data['models'][target] = {
            'coef': models[target].coef_.tolist(),
            'intercept': float(models[target].intercept_),
            'norm_params': norm_params[target],
            'cv_metrics': cv_results[target]
        }
    
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(model_data, f, indent=2, ensure_ascii=False)
    
    print(f"   ✅ Saved individual models to {args.output}")
    print("\n✅ TRAINING COMPLETE")


if __name__ == '__main__':
    sys.exit(main())