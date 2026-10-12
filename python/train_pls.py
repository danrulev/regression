#!/usr/bin/env python3
"""
train_pls.py — PLS-регрессия (Partial Least Squares).
ИСПРАВЛЕНО: корректная работа с одномерными таргетами.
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


def get_quality_label(r2: float) -> str:
    if r2 > 0.85: return "✅ Отлично"
    elif r2 > 0.70: return "✅ Хорошо"
    elif r2 > 0.50: return "⚠️ Удовл."
    else: return "❌ Низкое"


def calculate_vip(pls_model):
    """
    Вычисляет VIP (Variable Importance in Projection) для PLS модели.
    ИСПРАВЛЕНО: работает с любой формой y_loadings_ (в том числе для одного таргета).
    
    VIP > 1 — признак важен для модели.
    VIP < 0.8 — признак маловажен.
    """
    t = pls_model.x_scores_       # (n_samples, n_components)
    w = pls_model.x_weights_      # (n_features, n_components)
    q = np.atleast_2d(pls_model.y_loadings_)  # гарантируем 2D форму
    
    p, h = w.shape  # p = число признаков, h = число компонент
    
    vips = np.zeros(p)
    
    # s[j] — вклад j-й компоненты в объяснённую дисперсию Y
    # s[j] = (t_j^T @ t_j) * Σ_q (q[q, j]^2)
    s = np.zeros(h)
    for j in range(h):
        t_j_sq = t[:, j] @ t[:, j]
        q_j_sq = np.sum(q[:, j] ** 2)
        s[j] = t_j_sq * q_j_sq
    
    total_s = np.sum(s)
    
    if total_s < 1e-10:
        return np.zeros(p)
    
    for i in range(p):
        # weight[i, j] = (w[i, j] / ||w[:, j]||)^2
        weight = np.zeros(h)
        for j in range(h):
            norm_w = np.linalg.norm(w[:, j])
            if norm_w > 1e-10:
                weight[j] = (w[i, j] / norm_w) ** 2
        
        # VIP_i = sqrt(p * Σ_j (s[j] * weight[i,j]) / Σ s[j])
        vips[i] = np.sqrt(p * np.sum(s * weight) / total_s)
    
    return vips


def remove_outliers_individual(X, y_series):
    """Удаляет выбросы по IQR для одного таргета"""
    Q1 = y_series.quantile(0.25)
    Q3 = y_series.quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    mask = (y_series >= lower) & (y_series <= upper)
    return X[mask], y_series[mask], (~mask).sum()


def safe_to_list(arr):
    """Безопасно преобразует numpy array в list для JSON"""
    if arr is None:
        return None
    if hasattr(arr, 'tolist'):
        result = arr.tolist()
        # Если это был 2D массив (1, n), делаем flat
        if isinstance(result, list) and len(result) > 0 and isinstance(result[0], list):
            return result[0]
        return result
    return list(arr)


def main():
    parser = argparse.ArgumentParser(description='PLS Regression for Asphalt Concrete')
    parser.add_argument('--input', type=str, default=str(PROJECT_ROOT / 'export' / 'training_data.csv'))
    parser.add_argument('--output', type=str, default=str(PROJECT_ROOT / 'export' / 'model_pls.json'))
    parser.add_argument('--remove-outliers', action='store_true')
    parser.add_argument('--robust', action='store_true')
    parser.add_argument('--max-components', type=int, default=10)
    args = parser.parse_args()
    
    print("=" * 80)
    print("🔬 PLS-РЕГРЕССИЯ (PARTIAL LEAST SQUARES)")
    print("=" * 80)
    print("Метод: линейная регрессия на латентных компонентах")
    print("Преимущество: не требует удаления мультиколлинеарных признаков")
    print()
    
    X_raw, y, feature_order, target_order = load_training_data_raw(args.input)
    
    if feature_order != sorted(feature_order):
        feature_order = sorted(feature_order)
        X_raw = X_raw[feature_order]
    
    print(f"📊 Данные: {len(X_raw)} образцов, {len(feature_order)} признаков, {len(target_order)} таргетов")
    
    scaler_class = RobustScaler if args.robust else StandardScaler
    max_comp = min(args.max_components, len(feature_order), len(X_raw) - 1)
    
    print(f"\n🔍 Поиск оптимального числа компонент (1..{max_comp})...")
    
    cv_results = {}
    models = {}
    vip_scores = {}
    all_norm_params = {}
    
    for target in target_order:
        print(f"\n{'═' * 80}")
        print(f"🎯 Target: {target}")
        print(f"{'═' * 80}")
        
        X_train = X_raw.copy()
        y_target = y[target].copy()
        
        outliers_count = 0
        if args.remove_outliers:
            X_train, y_target, outliers_count = remove_outliers_individual(X_train, y_target)
            print(f"   Выбросы удалены: {outliers_count} | Осталось: {len(X_train)}")
        
        pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', scaler_class()),
            ('pls', PLSRegression(scale=False))
        ])
        
        param_grid = {
            'pls__n_components': list(range(1, max_comp + 1))
        }
        
        cv = KFold(n_splits=5, shuffle=True, random_state=42)
        grid_search = GridSearchCV(
            pipeline, param_grid, cv=cv, 
            scoring='r2', n_jobs=-1
        )
        grid_search.fit(X_train, y_target)
        
        best_n = grid_search.best_params_['pls__n_components']
        print(f"   ✅ Оптимальное число компонент: {best_n}")
        
        pipeline.set_params(pls__n_components=best_n)
        
        # Honest CV
        y_pred_cv = cross_val_predict(pipeline, X_train, y_target, cv=cv)
        # PLSRegression возвращает (n_samples, 1) для одного таргета
        if y_pred_cv.ndim > 1:
            y_pred_cv = y_pred_cv.ravel()
        
        y_vals = y_target.values.ravel()
        mask = ~(np.isnan(y_vals) | np.isnan(y_pred_cv))
        
        r2 = r2_score(y_vals[mask], y_pred_cv[mask])
        mae = mean_absolute_error(y_vals[mask], y_pred_cv[mask])
        rmse = np.sqrt(mean_squared_error(y_vals[mask], y_pred_cv[mask]))
        
        unit = TARGET_UNITS.get(target, '')
        quality = get_quality_label(r2)
        print(f"   R²={r2:.4f} | MAE={mae:.4f} {unit} | RMSE={rmse:.4f} {unit} | {quality}")
        
        cv_results[target] = {
            'r2': r2, 'mae': mae, 'rmse': rmse, 
            'n_components': best_n, 'outliers_removed': outliers_count
        }
        
        # Обучаем финальную модель
        pipeline.fit(X_train, y_target)
        
        pls_model = pipeline.named_steps['pls']
        models[target] = pls_model
        
        # VIP-скоринг
        try:
            vips = calculate_vip(pls_model)
            vip_df = pd.DataFrame({
                'feature': feature_order,
                'VIP': vips
            }).sort_values('VIP', ascending=False)
            
            vip_scores[target] = vip_df
            
            print(f"\n   📊 VIP-скоринг (Variable Importance in Projection):")
            print(f"   {'Признак':<30s} {'VIP':>8s} {'Оценка':>10s}")
            print(f"   {'─' * 50}")
            for _, row in vip_df.iterrows():
                if row['VIP'] > 1.0:
                    label = "⭐ Важен"
                elif row['VIP'] > 0.8:
                    label = "⚠️ Умерен"
                else:
                    label = "—"
                print(f"   {row['feature']:<30s} {row['VIP']:>8.3f} {label:>10s}")
        except Exception as e:
            print(f"   ⚠️  Ошибка VIP: {e}")
            vip_scores[target] = pd.DataFrame({'feature': feature_order, 'VIP': np.zeros(len(feature_order))})
        
        # Параметры нормализации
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
    # СВОДНАЯ ТАБЛИЦА
    # =========================================================================
    print("\n" + "=" * 80)
    print("📊 ИТОГОВЫЕ РЕЗУЛЬТАТЫ PLS-РЕГРЕССИИ")
    print("=" * 80)
    print(f"{'Target':<20s} {'R²':>8s} {'MAE':>10s} {'RMSE':>10s} {'Комп.':>6s} {'Выбр.':>6s}")
    print("─" * 80)
    for target in target_order:
        m = cv_results[target]
        print(f"{target:<20s} {m['r2']:>8.4f} {m['mae']:>8.4f} {m['rmse']:>8.4f} {m['n_components']:>6d} {m['outliers_removed']:>6d}")
    
    # Сравнение с Ridge
    print("\n" + "=" * 80)
    print("📊 СРАВНЕНИЕ С Ridge+VIF (лучшие предыдущие результаты)")
    print("=" * 80)
    ridge_baseline = {
        'max_density': 0.1552,
        'bulk_density': 0.1496,
        'water_resistance': 0.1491,
        'rut_depth_mm': 0.1779
    }
    print(f"{'Target':<20s} {'Ridge+VIF':>10s} {'PLS':>10s} {'Δ':>10s}")
    print("─" * 55)
    for target in target_order:
        ridge_r2 = ridge_baseline.get(target, 0)
        pls_r2 = cv_results[target]['r2']
        delta = pls_r2 - ridge_r2
        arrow = "↑" if delta > 0 else ("↓" if delta < 0 else "→")
        print(f"{target:<20s} {ridge_r2:>10.4f} {pls_r2:>10.4f} {arrow}{abs(delta):>9.4f}")
    
    # =========================================================================
    # ТАБЛИЦА VIP ДЛЯ СТАТЬИ
    # =========================================================================
    print("\n" + "=" * 80)
    print("📝 ТАБЛИЦА VIP-СКОРИНГА ДЛЯ НАУЧНОЙ СТАТЬИ")
    print("=" * 80)
    
    vip_summary = pd.DataFrame(index=feature_order)
    for target in target_order:
        vip_summary[target] = vip_scores[target].set_index('feature')['VIP']
    
    vip_summary['mean_VIP'] = vip_summary.mean(axis=1)
    vip_summary = vip_summary.sort_values('mean_VIP', ascending=False)
    
    print(f"\n{'Признак':<30s}", end="")
    for t in target_order:
        short_t = t[:12]
        print(f" {short_t:>12s}", end="")
    print(f" {'Средний VIP':>12s}")
    print("─" * (30 + 13 * (len(target_order) + 1)))
    
    for feat, row in vip_summary.iterrows():
        print(f"{feat:<30s}", end="")
        for t in target_order:
            val = row[t]
            marker = "⭐" if val > 1.0 else "  "
            print(f" {marker}{val:>8.3f}", end="")
        print(f" {row['mean_VIP']:>12.3f}")
    
    # =========================================================================
    # ЭКСПОРТ
    # =========================================================================
    print(f"\n💾 Exporting model to {args.output}...")
    
    model_data = {
        'model_type': 'PLS',
        'feature_order': feature_order,
        'target_order': target_order,
        'models': {}
    }
    
    for target in target_order:
        pls = models[target]
        
        # Безопасное извлечение коэффициентов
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
            'coef': coef_list,
            'intercept': intercept_val,
            'x_mean': safe_to_list(getattr(pls, '_x_mean', None)),
            'x_std': safe_to_list(getattr(pls, '_x_std', None)),
            'y_mean': safe_to_list(getattr(pls, '_y_mean', None)),
            'norm_params': all_norm_params[target],
            'vip_scores': {row['feature']: float(row['VIP']) 
                          for _, row in vip_scores[target].iterrows()},
            'cv_metrics': cv_results[target]
        }
    
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(model_data, f, indent=2, ensure_ascii=False, default=str)
    
    print(f"   ✅ Saved to {args.output}")
    print("\n✅ PLS TRAINING COMPLETE")
    
    # =========================================================================
    # ИТОГОВЫЕ ВЫВОДЫ
    # =========================================================================
    print("\n" + "=" * 80)
    print("📈 ИТОГОВАЯ ОЦЕНКА")
    print("=" * 80)
    avg_r2 = np.mean([cv_results[t]['r2'] for t in target_order])
    print(f"Средний R² по всем таргетам: {avg_r2:.4f}")
    
    if avg_r2 > 0.3:
        print("✅ Хороший результат для линейной модели на мультиколлинеарных данных!")
    elif avg_r2 > 0.15:
        print("⚠️  Удовлетворительно. Для улучшения можно попробовать RobustScaler или удаление выбросов.")
    else:
        print("❌ Требуется дальнейшая работа с данными или более сложные модели.")


if __name__ == '__main__':
    sys.exit(main())