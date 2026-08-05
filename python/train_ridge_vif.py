#!/usr/bin/env python3
"""
train_ridge_vif.py — Ridge регрессия с итеративным удалением признаков по VIF.
Для научной статьи: статистически корректный подход к мультиколлинеарности.
"""
import argparse
import sys
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge, Lasso
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_predict, GridSearchCV
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.linear_model import LinearRegression

SCRIPT_DIR = Path(__file__).parent.absolute()
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.data_loader import load_training_data_raw, TARGET_UNITS


def get_quality_label(r2: float) -> str:
    if r2 > 0.85: return "✅ Отлично"
    elif r2 > 0.70: return "✅ Хорошо"
    elif r2 > 0.50: return "⚠️ Удовл."
    else: return "❌ Низкое"


def calculate_vif(X: pd.DataFrame) -> pd.DataFrame:
    """Вычисляет VIF для каждого признака"""
    vif_data = []
    X_clean = X.dropna()
    
    for col in X_clean.columns:
        X_others = X_clean.drop(columns=[col])
        y_col = X_clean[col]
        
        model = LinearRegression()
        model.fit(X_others, y_col)
        r_squared = model.score(X_others, y_col)
        
        vif = 1 / (1 - r_squared) if r_squared < 0.999 else np.inf
        
        vif_data.append({
            'feature': col,
            'VIF': vif,
            'R²': r_squared
        })
    
    return pd.DataFrame(vif_data)


def iterative_vif_removal(X: pd.DataFrame, threshold: float = 10.0) -> tuple:
    """
    Итеративно удаляет признаки с высоким VIF.
    На каждой итерации удаляет признак с НАИБОЛЬШИМ VIF.
    """
    X_filtered = X.copy()
    removed_features = []
    vif_history = []
    
    print(f"\n🔄 Итеративное удаление признаков (VIF > {threshold})")
    print("=" * 80)
    
    iteration = 0
    while True:
        iteration += 1
        vif_df = calculate_vif(X_filtered)
        vif_df = vif_df.sort_values('VIF', ascending=False)
        
        max_vif = vif_df.iloc[0]['VIF']
        worst_feature = vif_df.iloc[0]['feature']
        
        if max_vif <= threshold:
            print(f"\n✅ Остановка: все VIF ≤ {threshold}")
            break
        
        if iteration <= 5 or iteration % 5 == 0:
            print(f"   Итерация {iteration}: удаляем '{worst_feature}' (VIF={max_vif:.2f})")
        
        removed_features.append({
            'iteration': iteration,
            'feature': worst_feature,
            'VIF': max_vif
        })
        
        X_filtered = X_filtered.drop(columns=[worst_feature])
    
    print(f"\n📊 Итого удалено: {len(removed_features)} признаков")
    print(f"📊 Осталось: {len(X_filtered.columns)} признаков")
    print(f"📊 Оставшиеся признаки: {list(X_filtered.columns)}")
    
    return X_filtered, removed_features


def remove_outliers_individual(X: pd.DataFrame, y: pd.Series, target_name: str) -> tuple:
    """
    Удаляет выбросы индивидуально для каждого таргета.
    Использует IQR метод только для текущего таргета.
    """
    Q1 = y.quantile(0.25)
    Q3 = y.quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    
    mask = (y >= lower) & (y <= upper)
    
    outliers_count = (~mask).sum()
    print(f"   Выбросы {target_name}: {outliers_count} ({outliers_count/len(y)*100:.1f}%)")
    
    return X[mask], y[mask]


def main():
    parser = argparse.ArgumentParser(description='Ridge with VIF-based feature selection')
    parser.add_argument('--input', type=str, default=str(PROJECT_ROOT / 'export' / 'training_data.csv'))
    parser.add_argument('--output', type=str, default=str(PROJECT_ROOT / 'export' / 'model_vif.json'))
    parser.add_argument('--vif-threshold', type=float, default=10.0,
                        help='VIF threshold for feature removal (default: 10.0)')
    parser.add_argument('--remove-outliers', action='store_true',
                        help='Remove outliers individually for each target')
    parser.add_argument('--robust', action='store_true',
                        help='Use RobustScaler instead of StandardScaler')
    args = parser.parse_args()
    
    print("=" * 80)
    print("🔬 RIDGE РЕГРЕССИЯ С VIF-BASED FEATURE SELECTION")
    print("=" * 80)
    
    X_raw, y, feature_order, target_order = load_training_data_raw(args.input)
    
    if feature_order != sorted(feature_order):
        feature_order = sorted(feature_order)
        X_raw = X_raw[feature_order]
    
    print(f"\n📊 Исходные данные: {len(X_raw)} samples, {len(feature_order)} features")
    
    # =========================================================================
    # 1. ИТЕРАТИВНОЕ УДАЛЕНИЕ ПРИЗНАКОВ ПО VIF
    # =========================================================================
    X_filtered, removed_features = iterative_vif_removal(X_raw, args.vif_threshold)
    feature_order_filtered = list(X_filtered.columns)
    
    # =========================================================================
    # 2. ОБУЧЕНИЕ МОДЕЛЕЙ
    # =========================================================================
    print("\n" + "=" * 80)
    print("🎯 ОБУЧЕНИЕ МОДЕЛЕЙ ДЛЯ КАЖДОГО ТАРГЕТА")
    print("=" * 80)
    
    scaler_class = RobustScaler if args.robust else StandardScaler
    
    cv_results = {}
    models = {}
    norm_params = {}
    
    for target in target_order:
        print(f"\n{'─' * 80}")
        print(f"📊 Target: {target}")
        print(f"{'─' * 80}")
        
        X_train = X_filtered.copy()
        y_target = y[target].copy()
        
        # Индивидуальное удаление выбросов
        if args.remove_outliers:
            X_train, y_target = remove_outliers_individual(X_train, y_target, target)
            print(f"   Осталось образцов: {len(X_train)}")
        
        # Pipeline
        pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', scaler_class()),
            ('model', Ridge())
        ])
        
        # GridSearch
        param_grid = {'model__alpha': [0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0]}
        grid_search = GridSearchCV(pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1)
        grid_search.fit(X_train, y_target)
        
        best_alpha = grid_search.best_params_['model__alpha']
        print(f"   ✅ Best Alpha: {best_alpha}")
        
        # Финальная модель
        pipeline.set_params(model__alpha=best_alpha)
        
        # Honest CV
        y_pred_cv = cross_val_predict(pipeline, X_train, y_target, cv=5)
        mask = ~(np.isnan(y_target.values) | np.isnan(y_pred_cv))
        
        r2 = r2_score(y_target.values[mask], y_pred_cv[mask])
        mae = mean_absolute_error(y_target.values[mask], y_pred_cv[mask])
        rmse = np.sqrt(mean_squared_error(y_target.values[mask], y_pred_cv[mask]))
        
        unit = TARGET_UNITS.get(target, '')
        quality = get_quality_label(r2)
        print(f"   R²={r2:.4f} | MAE={mae:.4f} {unit} | RMSE={rmse:.4f} {unit} | {quality}")
        
        cv_results[target] = {'r2': r2, 'mae': mae, 'rmse': rmse, 'alpha': best_alpha}
        
        # Обучаем финальную модель
        pipeline.fit(X_train, y_target)
        models[target] = pipeline.named_steps['model']
        
        # Параметры нормализации
        scaler = pipeline.named_steps['scaler']
        if args.robust:
            norm_params[target] = {
                "center": scaler.center_.tolist(),
                "scale": scaler.scale_.tolist(),
                "method": "robust"
            }
        else:
            norm_params[target] = {
                "mean": scaler.mean_.tolist(),
                "std": scaler.scale_.tolist(),
                "method": "zscore"
            }
        
        # Коэффициенты
        coef = pipeline.named_steps['model'].coef_
        intercept = pipeline.named_steps['model'].intercept_
        
        coef_importance = sorted(
            zip(feature_order_filtered, coef),
            key=lambda x: abs(x[1]),
            reverse=True
        )
        
        print(f"\n   📈 Top-5 признаков:")
        for feat, c in coef_importance[:5]:
            print(f"      {feat:30s} : {c:+.6f}")
    
    # =========================================================================
    # 3. СВОДНАЯ ТАБЛИЦА
    # =========================================================================
    print("\n" + "=" * 80)
    print("📊 ИТОГОВЫЕ РЕЗУЛЬТАТЫ")
    print("=" * 80)
    print(f"{'Target':<35s} {'R²':>8s} {'MAE':>10s} {'RMSE':>10s} {'Alpha':>10s}")
    print("─" * 80)
    for target in target_order:
        metrics = cv_results[target]
        print(f"{target:<35s} {metrics['r2']:>8.4f} {metrics['mae']:>8.4f} {metrics['rmse']:>8.4f} {metrics['alpha']:>10.3f}")
    
    # =========================================================================
    # 4. ЭКСПОРТ
    # =========================================================================
    print(f"\n💾 Exporting model to {args.output}...")
    
    import json
    model_data = {
        'feature_order': feature_order_filtered,
        'target_order': target_order,
        'removed_features': removed_features,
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
    
    print(f"   ✅ Saved to {args.output}")
    print("\n✅ TRAINING COMPLETE")


if __name__ == '__main__':
    sys.exit(main())