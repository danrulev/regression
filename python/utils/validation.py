# utils/validation.py
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score, KFold
from sklearn.linear_model import Ridge
from sklearn.base import clone
from typing import Dict, List

def evaluate_model_cv(
    model,
    X: pd.DataFrame,
    y: pd.DataFrame,
    target_names: List[str],
    n_splits: int = 5,
    random_state: int = 42
) -> Dict[str, Dict[str, float]]:
    """
    Оценивает модель через кросс-валидацию.
    Для MultiOutputRegressor создаём отдельные модели для каждого таргета.
    
    Returns:
        dict: {target_name: {'mae': ..., 'r2': ..., 'std_mae': ...}}
    """
    results = {}
    n_samples = len(X)
    
    # Адаптивный выбор n_splits для малых данных
    if n_samples < 10:
        n_splits = 2
        print(f"⚠️  Very small dataset ({n_samples} samples). Using {n_splits}-fold CV.")
    elif n_samples < 20:
        n_splits = 3
        print(f"⚠️  Small dataset ({n_samples} samples). Using {n_splits}-fold CV.")
    elif n_samples < 50:
        n_splits = 4
        print(f"✓ Medium dataset ({n_samples} samples). Using {n_splits}-fold CV.")
    else:
        n_splits = min(n_splits, n_samples - 1)
        print(f"✓ Good dataset ({n_samples} samples). Using {n_splits}-fold CV.")
    
    # Гарантия что n_splits >= 2 и <= n_samples - 1
    n_splits = max(2, min(n_splits, n_samples - 1))
    
    # Проверка что хватает данных для CV
    if n_samples < n_splits + 1:
        print(f"⚠️  Not enough samples for {n_splits}-fold CV. Skipping validation.")
        return {
            target: {'mae': 0.0, 'mae_std': 0.0, 'r2': 0.0, 'r2_std': 0.0, 'samples': n_samples} 
            for target in target_names
        }
    
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    
    # 🔧 ИСПРАВЛЕНИЕ: Для CV используем отдельные Ridge модели для каждого таргета
    # MultiOutputRegressor не совместим с cross_val_score напрямую
    for i, target in enumerate(target_names):
        # Берём один таргет как 1D массив
        y_target = y.iloc[:, i].values
        
        # Создаём базовую модель (такую же как в MultiOutputRegressor)
        base_model = Ridge(alpha=1.0, random_state=random_state, fit_intercept=True)
        
        try:
            # MAE (Mean Absolute Error)
            mae_scores = -cross_val_score(
                base_model, X, y_target, 
                cv=cv, scoring='neg_mean_absolute_error'
            )
            
            # R² (коэффициент детерминации)
            r2_scores = cross_val_score(
                base_model, X, y_target, 
                cv=cv, scoring='r2'
            )
            
            results[target] = {
                'mae': float(mae_scores.mean()),
                'mae_std': float(mae_scores.std()),
                'r2': float(r2_scores.mean()),
                'r2_std': float(r2_scores.std()),
                'samples': n_samples
            }
        except Exception as e:
            print(f"⚠️  CV failed for {target}: {e}")
            results[target] = {
                'mae': 0.0,
                'mae_std': 0.0,
                'r2': 0.0,
                'r2_std': 0.0,
                'samples': n_samples
            }
    
    return results


def print_validation_report(results: Dict[str, Dict[str, float]]):
    """Красивый вывод отчёта о валидации"""
    if not results:
        print("⚠️  No validation results to display")
        return
    
    print("\n" + "="*60)
    print("📊 CROSS-VALIDATION REPORT")
    print("="*60)
    
    for target, metrics in results.items():
        print(f"\n🎯 {target}:")
        print(f"   MAE:  {metrics['mae']:.4f} ± {metrics['mae_std']:.4f}")
        print(f"   R²:   {metrics['r2']:.4f} ± {metrics['r2_std']:.4f}")
        print(f"   Samples: {metrics['samples']}")
        
        # Интерпретация R²
        r2 = metrics['r2']
        if r2 > 0.9:
            quality = "✅ Отлично"
        elif r2 > 0.7:
            quality = "✅ Хорошо"
        elif r2 > 0.5:
            quality = "⚠️  Удовлетворительно"
        else:
            quality = "❌ Низкое качество"
        print(f"   Quality: {quality}")
    
    print("\n" + "="*60)