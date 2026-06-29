# utils/validation.py
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score, KFold, cross_val_predict
from sklearn.base import clone
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from typing import Dict, List

# 🔧 Импортируем физические границы
from utils.data_loader import PHYSICAL_BOUNDS


def evaluate_model_cv(
    model, X: pd.DataFrame, y: pd.DataFrame, target_names: List[str],
    n_splits: int = 5, random_state: int = 42
) -> Dict[str, Dict[str, float]]:
    """
    Выполняет k-fold кросс-валидацию с расчётом MAE, RMSE и R² для каждого таргета.
    """
    results = {}
    n_samples = len(X)
    n_splits = max(2, min(n_splits, n_samples - 1))
    
    if n_samples < n_splits + 1:
        return {t: {'mae': 0.0, 'mae_std': 0.0, 'rmse': 0.0, 'rmse_std': 0.0,
                    'r2': 0.0, 'r2_std': 0.0, 'samples': n_samples} 
                for t in target_names}
    
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    
    for i, target in enumerate(target_names):
        y_target = y.iloc[:, i].values
        try:
            estimator = clone(model.estimator) if isinstance(model, MultiOutputRegressor) else clone(model)
            
            # 🔧 Используем cross_val_predict для получения честных прогнозов
            y_pred_cv = cross_val_predict(estimator, X, y_target, cv=cv)
            
            # Вычисляем метрики на out-of-fold прогнозах
            mae = mean_absolute_error(y_target, y_pred_cv)
            rmse = np.sqrt(mean_squared_error(y_target, y_pred_cv))
            r2 = r2_score(y_target, y_pred_cv)
            
            # Также получаем std через cross_val_score для R²
            r2_scores = cross_val_score(estimator, X, y_target, cv=cv, scoring='r2')
            mae_scores = -cross_val_score(estimator, X, y_target, cv=cv, 
                                          scoring='neg_mean_absolute_error')
            
            # 🔧 Проверка попадания в физические границы
            in_bounds_pct = 0.0
            if target in PHYSICAL_BOUNDS:
                low, high = PHYSICAL_BOUNDS[target]
                in_bounds = np.sum((y_pred_cv >= low) & (y_pred_cv <= high))
                in_bounds_pct = float(in_bounds / len(y_pred_cv) * 100)
            
            results[target] = {
                'mae': float(mae),
                'mae_std': float(mae_scores.std()),
                'rmse': float(rmse),
                'rmse_std': float(np.std([np.sqrt(max(0, -s)) for s in 
                    -cross_val_score(estimator, X, y_target, cv=cv, 
                                    scoring='neg_mean_squared_error')])),
                'r2': float(r2),
                'r2_std': float(r2_scores.std()),
                'in_bounds_pct': in_bounds_pct,
                'samples': n_samples
            }
        except Exception as e:
            print(f"⚠️  CV failed for {target}: {e}")
            results[target] = {
                'mae': 0.0, 'mae_std': 0.0, 'rmse': 0.0, 'rmse_std': 0.0,
                'r2': 0.0, 'r2_std': 0.0, 'in_bounds_pct': 0.0, 'samples': n_samples
            }
            
    return results


def print_validation_report(results: Dict[str, Dict[str, float]]):
    """Выводит красивый отчёт по кросс-валидации."""
    print("\n" + "="*70)
    print("📊 CROSS-VALIDATION REPORT (ГОСТ Р 58406.2-2020)")
    print("="*70)
    
    # Заголовок таблицы
    print(f"\n{'Таргет':<20s} {'MAE':>10s} {'RMSE':>10s} {'R²':>10s} {'В допуске':>10s} {'Качество':>12s}")
    print("-" * 70)
    
    for target, metrics in results.items():
        # Определение качества
        r2 = metrics['r2']
        if r2 > 0.8:
            quality = "✅ Отлично"
        elif r2 > 0.6:
            quality = "✅ Хорошо"
        elif r2 > 0.4:
            quality = "⚠️  Удовл."
        else:
            quality = "❌ Низкое"
        
        in_bounds_str = f"{metrics['in_bounds_pct']:.0f}%" if metrics['in_bounds_pct'] > 0 else "—"
        
        print(f"{target:<20s} "
              f"{metrics['mae']:>10.4f} "
              f"{metrics['rmse']:>10.4f} "
              f"{metrics['r2']:>10.4f} "
              f"{in_bounds_str:>10s} "
              f"{quality:>12s}")
    
    print("="*70)
    
    # 🔧 Итоговые предупреждения
    print("\n📌 Детальный анализ:")
    for target, metrics in results.items():
        r2 = metrics['r2']
        if r2 < 0.5:
            print(f"   ⚠️  {target}: R² = {r2:.3f} (ниже порога 0.5)")
            print(f"      → Рекомендации: увеличить α, собрать больше данных, "
                  f"или добавить нелинейные признаки")
        
        if metrics['in_bounds_pct'] > 0 and metrics['in_bounds_pct'] < 80:
            print(f"   ⚠️  {target}: только {metrics['in_bounds_pct']:.0f}% прогнозов в физ. границах")
            print(f"      → Модель часто выходит за пределы ГОСТ, требуется калибровка")