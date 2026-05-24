import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score, KFold
from sklearn.base import clone
from sklearn.multioutput import MultiOutputRegressor
from typing import Dict, List

def evaluate_model_cv(
    model, X: pd.DataFrame, y: pd.DataFrame, target_names: List[str],
    n_splits: int = 5, random_state: int = 42
) -> Dict[str, Dict[str, float]]:
    results = {}
    n_samples = len(X)
    # Защита от слишком большого количества сплитов для малого датасета
    n_splits = max(2, min(n_splits, n_samples - 1))
    
    if n_samples < 5:
        return {t: {'mae': 0.0, 'mae_std': 0.0, 'r2': 0.0, 'r2_std': 0.0, 'samples': n_samples} for t in target_names}

    cv = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    for i, target in enumerate(target_names):
        y_target = y.iloc[:, i].values
        try:
            # Клонируем базовый оценщик для валидации
            estimator = clone(model.estimator) if isinstance(model, MultiOutputRegressor) else clone(model)
            
            mae_scores = -cross_val_score(estimator, X, y_target, cv=cv, scoring='neg_mean_absolute_error')
            r2_scores = cross_val_score(estimator, X, y_target, cv=cv, scoring='r2')
            
            results[target] = {
                'mae': float(mae_scores.mean()),
                'mae_std': float(mae_scores.std()),
                'r2': float(r2_scores.mean()),
                'r2_std': float(r2_scores.std()),
                'samples': n_samples
            }
        except Exception as e:
            print(f"⚠️  CV failed for {target}: {e}")
            results[target] = {'mae': 0.0, 'mae_std': 0.0, 'r2': 0.0, 'r2_std': 0.0, 'samples': n_samples}
            
    return results

def print_validation_report(results: Dict[str, Dict[str, float]]):
    print("\n" + "=" * 60)
    print("📊 CROSS-VALIDATION REPORT")
    print("=" * 60)
    for target, metrics in results.items():
        print(f"\n🎯 {target}:")
        print(f"   MAE:  {metrics['mae']:.4f} ± {metrics['mae_std']:.4f}")
        print(f"   R²:   {metrics['r2']:.4f} ± {metrics['r2_std']:.4f}")
        
        quality = "✅ Отлично" if metrics['r2'] > 0.9 else "✅ Хорошо" if metrics['r2'] > 0.7 else "️  Удовл." if metrics['r2'] > 0.5 else "❌ Низкое"
        print(f"   Quality: {quality}")
    print("\n" + "=" * 60)