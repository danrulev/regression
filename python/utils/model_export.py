# utils/model_export.py
import json
from pathlib import Path
from typing import Dict, List
import numpy as np

def export_model_for_go(
    model,
    feature_order: List[str],
    target_order: List[str],
    norm_params: Dict,
    output_path: str
) -> Dict:
    """
    Экспортирует модель в JSON, совместимый с Go PredictionModel.
    
    Формат:
    {
        "intercept": {"strength_mpa": 5.1, "density_gcm3": 2.4, ...},
        "coefficients": {
            "bitumen_mass": {"strength_mpa": 0.02, "density_gcm3": 0.001, ...},
            ...
        },
        "feature_order": [...],
        "target_order": [...],
        "norm_params": {...}
    }
    """
    # intercept: target -> value
    intercept = {}
    for i, target in enumerate(target_order):
        intercept[target] = float(model.estimators_[i].intercept_)
    
    # coefficients: feature -> (target -> coef)
    coefficients = {}
    for i, fname in enumerate(feature_order):
        coefficients[fname] = {}
        for j, target in enumerate(target_order):
            coef = float(model.estimators_[j].coef_[i])
            coefficients[fname][target] = coef
    
    # Собираем итоговый объект
    export_data = {
        "intercept": intercept,
        "coefficients": coefficients,
        "feature_order": feature_order,
        "target_order": target_order,
        "norm_params": norm_params,
        "metadata": {
            "model_type": "Ridge",
            "alpha": getattr(model.estimators_[0], 'alpha', None),
            "n_features": len(feature_order),
            "n_targets": len(target_order)
        }
    }
    
    # Сохраняем в файл
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(export_data, f, indent=2, ensure_ascii=False)
    
    return export_data