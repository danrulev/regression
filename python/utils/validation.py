# utils/validation.py
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score, KFold
from sklearn.base import clone
from sklearn.multioutput import MultiOutputRegressor
from typing import Dict, List
import warnings

def evaluate_model_cv(
    model, X: pd.DataFrame, y: pd.DataFrame, target_names: List[str],
    n_splits: int = 5, random_state: int = 42
) -> Dict[str, Dict[str, float]]:
    """
    ⚠️ ВАЖНО: Данная функция предполагает, что X уже нормализован.
    Это нарушает строгий принцип CV (data leakage). 
    Результаты являются оценкой ВЕРХНЕЙ ГРАНИЦЫ качества.
    Для строгой валидации нормализация должна выполняться внутри CV-цикла.
    """
    results = {}
    n_samples = len(X)
    # Корректная проверка минимального размера выборки
    actual_splits = max(2, min(n_splits, n_samples))
    
    if n_samples < actual_splits + 1:
        warnings.warn(f"Выборка слишком мала ({n_samples}) для {actual_splits}-fold CV")
        return {t: {'mae': 0.0, 'mae_std': 0.0, 'r2': 0.0, 'r2_std': 0.0, 'samples': n_samples} 
                for t in target_names}
    
    cv = KFold(n_splits=actual_splits, shuffle=True, random_state=random_state)
    
    print(f"⚠️  WARNING: CV performed on PRE-NORMALIZED data.")
    print(f"   Metrics represent UPPER BOUND estimates due to potential data leakage.")
    print(f"   For publication, consider re-validating with Pipeline-based normalization.\n")
    
    for i, target in enumerate(target_names):
        y_target = y.iloc[:, i].values
        try:
            # Клонируем базовый эстиматор, а не MultiOutputRegressor целиком
            # Это гарантирует независимость параметров между фолдами
            if isinstance(model, MultiOutputRegressor):
                estimator = clone(model.estimator)
            else:
                estimator = clone(model)
            
            mae_scores = -cross_val_score(
                estimator, X, y_target, cv=cv, 
                scoring='neg_mean_absolute_error'
            )
            r2_scores = cross_val_score(
                estimator, X, y_target, cv=cv, 
                scoring='r2'
            )
            
            results[target] = {
                'mae': float(np.mean(mae_scores)),
                'mae_std': float(np.std(mae_scores)),
                'r2': float(np.mean(r2_scores)),
                'r2_std': float(np.std(r2_scores)),
                'samples': n_samples
            }
        except Exception as e:
            print(f"❌ CV failed for {target}: {e}")
            results[target] = {
                'mae': 0.0, 'mae_std': 0.0, 
                'r2': 0.0, 'r2_std': 0.0, 
                'samples': n_samples
            }
            
    return results

def print_validation_report(results: Dict[str, Dict[str, float]]):
    print("\n" + "="*60)
    print("📊 CROSS-VALIDATION REPORT (Upper Bound Estimate)")
    print("="*60)
    for target, metrics in results.items():
        print(f"\n🎯 {target}:")
        print(f"   MAE:  {metrics['mae']:.4f} ± {metrics['mae_std']:.4f}")
        print(f"   R²:   {metrics['r2']:.4f} ± {metrics['r2_std']:.4f}")
        
        if metrics['r2'] > 0.9:
            quality = "✅ Отлично"
        elif metrics['r2'] > 0.7:
            quality = "✅ Хорошо"
        elif metrics['r2'] > 0.5:
            quality = "⚠️  Удовл."
        else:
            quality = "❌ Низкое"
            
        print(f"   Quality: {quality}")
    print("\n" + "="*60)