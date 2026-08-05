#!/usr/bin/env python3
"""
train_pls_vip.py — PLS с feature selection на основе VIP-скоринга.
Оставляет только признаки с VIP > 0.8 и пересчитывает модель.
"""
import argparse
import sys
import json
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_predict, GridSearchCV, KFold
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

SCRIPT_DIR = Path(__file__).parent.absolute()
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.data_loader import load_training_data_raw, TARGET_UNITS
from train_pls import calculate_vip, get_quality_label, safe_to_list


def remove_outliers_individual(X, y_series):
    Q1 = y_series.quantile(0.25)
    Q3 = y_series.quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    mask = (y_series >= lower) & (y_series <= upper)
    return X[mask], y_series[mask], (~mask).sum()


def main():
    parser = argparse.ArgumentParser(description='VIP-guided PLS Regression')
    parser.add_argument('--input', type=str, default=str(PROJECT_ROOT / 'export' / 'training_data.csv'))
    parser.add_argument('--output', type=str, default=str(PROJECT_ROOT / 'export' / 'model_pls_vip.json'))
    parser.add_argument('--vip-threshold', type=float, default=0.8,
                        help='VIP threshold for feature selection')
    parser.add_argument('--max-components', type=int, default=7,
                        help='Maximum PLS components (reduced to prevent overfitting)')
    parser.add_argument('--robust', action='store_true')
    parser.add_argument('--remove-outliers', action='store_true')
    args = parser.parse_args()
    
    print("=" * 80)
    print("🔬 VIP-GUIDED PLS-РЕГРЕССИЯ")
    print("=" * 80)
    print(f"Отбор признаков: VIP > {args.vip_threshold}")
    print(f"Максимум компонент: {args.max_components}")
    print()
    
    X_raw, y, feature_order, target_order = load_training_data_raw(args.input)
    if feature_order != sorted(feature_order):
        feature_order = sorted(feature_order)
        X_raw = X_raw[feature_order]
    
    # =========================================================================
    # Этап 1: Первичный PLS для расчёта VIP (используем ВСЕ признаки)
    # =========================================================================
    print("🔍 ЭТАП 1: Расчёт VIP-скоринга на всех признаках...")
    print("=" * 80)
    
    scaler_class = RobustScaler if args.robust else StandardScaler
    
    # Объединённый VIP: усредняем VIP по всем таргетам для отбора общих признаков
    vip_sum = np.zeros(len(feature_order))
    vip_counts = np.zeros(len(feature_order))
    
    for target in target_order:
        X_train = X_raw.copy()
        y_target = y[target].copy()
        
        if args.remove_outliers:
            X_train, y_target, _ = remove_outliers_individual(X_train, y_target)
        
        pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', scaler_class()),
            ('pls', PLSRegression(scale=False, n_components=min(5, len(feature_order))))
        ])
        pipeline.fit(X_train, y_target)
        
        vips = calculate_vip(pipeline.named_steps['pls'])
        vip_sum += vips
        vip_counts += 1
    
    vip_mean = vip_sum / np.maximum(vip_counts, 1)
    
    # Отбираем признаки с VIP > threshold
    selected_mask = vip_mean > args.vip_threshold
    selected_features = [f for f, m in zip(feature_order, selected_mask) if m]
    
    print(f"\n📊 Отбор признаков (VIP > {args.vip_threshold}):")
    print(f"   Было: {len(feature_order)} | Осталось: {len(selected_features)}")
    print(f"\n   Отобранные признаки:")
    for feat, vip in sorted(zip(feature_order, vip_mean), key=lambda x: -x[1]):
        marker = "✅" if vip > args.vip_threshold else "❌"
        print(f"   {marker} {feat:<30s} VIP={vip:.3f}")
    
    if len(selected_features) < 3:
        print(f"\n⚠️  Слишком мало признаков! Снижаем порог VIP до {max(0.5, args.vip_threshold - 0.3)}")
        args.vip_threshold = max(0.5, args.vip_threshold - 0.3)
        selected_mask = vip_mean > args.vip_threshold
        selected_features = [f for f, m in zip(feature_order, selected_mask) if m]
    
    X_selected = X_raw[selected_features]
    
    # =========================================================================
    # Этап 2: Финальное обучение PLS на отобранных признаках
    # =========================================================================
    print(f"\n{'=' * 80}")
    print(f"🎯 ЭТАП 2: Финальное обучение PLS на {len(selected_features)} признаках")
    print(f"{'=' * 80}")
    
    max_comp = min(args.max_components, len(selected_features), len(X_raw) - 1)
    
    cv_results = {}
    models = {}
    all_norm_params = {}
    
    for target in target_order:
        print(f"\n{'─' * 80}")
        print(f"📊 Target: {target}")
        print(f"{'─' * 80}")
        
        X_train = X_selected.copy()
        y_target = y[target].copy()
        
        outliers_count = 0
        if args.remove_outliers:
            X_train, y_target, outliers_count = remove_outliers_individual(X_train, y_target)
            print(f"   Выбросы: {outliers_count} | Осталось: {len(X_train)}")
        
        pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', scaler_class()),
            ('pls', PLSRegression(scale=False))
        ])
        
        param_grid = {'pls__n_components': list(range(1, max_comp + 1))}
        cv = KFold(n_splits=5, shuffle=True, random_state=42)
        
        grid_search = GridSearchCV(pipeline, param_grid, cv=cv, scoring='r2', n_jobs=-1)
        grid_search.fit(X_train, y_target)
        
        best_n = grid_search.best_params_['pls__n_components']
        pipeline.set_params(pls__n_components=best_n)
        
        # Honest CV
        y_pred_cv = cross_val_predict(pipeline, X_train, y_target, cv=cv)
        if y_pred_cv.ndim > 1:
            y_pred_cv = y_pred_cv.ravel()
        y_vals = y_target.values.ravel()
        mask = ~(np.isnan(y_vals) | np.isnan(y_pred_cv))
        
        r2 = r2_score(y_vals[mask], y_pred_cv[mask])
        mae = mean_absolute_error(y_vals[mask], y_pred_cv[mask])
        rmse = np.sqrt(mean_squared_error(y_vals[mask], y_pred_cv[mask]))
        
        print(f"   ✅ Компонент: {best_n} | R²={r2:.4f} | MAE={mae:.4f} | RMSE={rmse:.4f}")
        print(f"   📈 {get_quality_label(r2)}")
        
        cv_results[target] = {'r2': r2, 'mae': mae, 'rmse': rmse, 'n_components': best_n}
        
        pipeline.fit(X_train, y_target)
        models[target] = pipeline.named_steps['pls']
        
        scaler = pipeline.named_steps['scaler']
        if args.robust:
            all_norm_params[target] = {
                "center": safe_to_list(scaler.center_),
                "scale": safe_to_list(scaler.scale_),
                "method": "robust"
            }
        else:
            all_norm_params[target] = {
                "mean": safe_to_list(scaler.mean_),
                "std": safe_to_list(scaler.scale_),
                "method": "zscore"
            }
    
    # =========================================================================
    # Сравнение результатов
    # =========================================================================
    print("\n" + "=" * 80)
    print("📊 ИТОГОВОЕ СРАВНЕНИЕ ВСЕХ ПОДХОДОВ")
    print("=" * 80)
    
    results_comparison = {
        'Ridge (baseline)': {'max_density': -0.43, 'bulk_density': -0.65, 'water_resistance': -0.54, 'rut_depth_mm': -0.16},
        'Ridge+VIF+outliers': {'max_density': 0.16, 'bulk_density': 0.15, 'water_resistance': 0.15, 'rut_depth_mm': 0.18},
        'PLS (все признаки)': {'max_density': 0.32, 'bulk_density': 0.29, 'water_resistance': 0.36, 'rut_depth_mm': 0.33},
    }
    
    current = {t: cv_results[t]['r2'] for t in target_order}
    results_comparison[f'PLS-VIP (текущий)'] = current
    
    print(f"\n{'Метод':<25s}", end="")
    for t in target_order:
        print(f" {t[:12]:>12s}", end="")
    print(f" {'Средний':>10s}")
    print("─" * (25 + 13 * (len(target_order) + 1)))
    
    for method, results in results_comparison.items():
        print(f"{method:<25s}", end="")
        r2_values = []
        for t in target_order:
            r2 = results.get(t, 0)
            r2_values.append(r2)
            print(f" {r2:>12.3f}", end="")
        print(f" {np.mean(r2_values):>10.3f}")
    
    # =========================================================================
    # Экспорт для Go
    # =========================================================================
    print(f"\n💾 Exporting model to {args.output}...")
    
    model_data = {
        'model_type': 'PLS',
        'feature_selection': 'VIP-based',
        'vip_threshold': args.vip_threshold,
        'feature_order': selected_features,
        'target_order': target_order,
        'models': {}
    }
    
    for target in target_order:
        pls = models[target]
        coef = pls.coef_
        if coef.ndim > 1:
            coef_list = coef[0].tolist()
        else:
            coef_list = coef.tolist()
        
        intercept = pls.intercept_
        if hasattr(intercept, '__len__'):
            intercept_val = float(intercept[0])
        else:
            intercept_val = float(intercept)
        
        model_data['models'][target] = {
            'n_components': int(cv_results[target]['n_components']),
            'x_loadings': safe_to_list(pls.x_loadings_),
            'y_loadings': safe_to_list(pls.y_loadings_),
            'x_weights': safe_to_list(pls.x_weights_),
            'x_scores': safe_to_list(pls.x_scores_),
            'coef': coef_list,
            'intercept': intercept_val,
            'x_mean': safe_to_list(getattr(pls, '_x_mean', None)),
            'x_std': safe_to_list(getattr(pls, '_x_std', None)),
            'y_mean': safe_to_list(getattr(pls, '_y_mean', None)),
            'norm_params': all_norm_params[target],
            'cv_metrics': cv_results[target]
        }
    
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(model_data, f, indent=2, ensure_ascii=False, default=str)
    
    print(f"   ✅ Saved to {args.output}")
    print("\n✅ VIP-GUIDED PLS TRAINING COMPLETE")


if __name__ == '__main__':
    sys.exit(main())