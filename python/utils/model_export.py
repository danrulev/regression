#!/usr/bin/env python3
"""
utils/model_export.py — Экспорт модели в JSON для Go-сервиса.
Совместим с PredictionModel struct из prediction.go
"""
import json
from pathlib import Path
from typing import Dict, List
from sklearn.multioutput import MultiOutputRegressor


def export_ridge_model_for_go(
    model: MultiOutputRegressor,
    feature_order: List[str],
    target_order: List[str],
    norm_params: Dict,
    output_path: str
) -> Dict:
    """
    Экспортирует Ridge модель.
    ВАЖНО: model.estimators_[j] соответствует j-му таргету из target_order.
           .coef_[i] соответствует i-му признаку из feature_order.
    """
    # Intercept: target -> value
    intercept = {}
    for j, target in enumerate(target_order):
        intercept[target] = float(model.estimators_[j].intercept_)
        
    # Coefficients: feature -> {target: coef}
    coefficients = {}
    for i, fname in enumerate(feature_order):
        coefficients[fname] = {}
        for j, target in enumerate(target_order):
            coef = float(model.estimators_[j].coef_[i])
            coefficients[fname][target] = coef
            
    export_data = {
        "model_type": "Ridge",
        "intercept": intercept,
        "coefficients": coefficients,
        "feature_order": feature_order,
        "target_order": target_order,
        "norm_params": norm_params,
        "metadata": {
            "alpha": getattr(model.estimators_[0], 'alpha', None),
            "n_features": len(feature_order),
            "n_targets": len(target_order)
        }
    }
    
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(export_data, f, indent=2, ensure_ascii=False)
        
    return export_data