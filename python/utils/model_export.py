# utils/model_export.py
import json
from pathlib import Path
from typing import Dict, List
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.multioutput import MultiOutputRegressor


def export_ridge_model_for_go(
    model: MultiOutputRegressor,
    feature_order: List[str],
    target_order: List[str],
    norm_params: Dict,
    output_path: str
) -> Dict:
    """
    Экспортирует Ridge модель в JSON, совместимый с Go PredictionModel.
    """
    # intercept: target -> value
    intercept = {}
    for i, target in enumerate(target_order):
        intercept[target] = float(model.estimators_[i].intercept_)
    
    # coefficients: feature -> (target -> coef)
    # ✅ КРИТИЧНО: внешний цикл по признакам, внутренний по таргетам
    coefficients = {}
    for i, fname in enumerate(feature_order):
        coefficients[fname] = {}
        for j, target in enumerate(target_order):
            # model.estimators_[j] - модель для j-го таргета
            # .coef_[i] - коэффициент для i-го признака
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


def export_tree_model_for_go(
    model: MultiOutputRegressor,
    feature_order: List[str],
    target_order: List[str],
    norm_params: Dict,
    output_path: str
) -> Dict:
    """
    Экспортирует DecisionTree модель в JSON для Go.
    """
    def _extract_tree_node(tree, node_id: int, feature_names: List[str]) -> Dict:
        """Рекурсивно извлекает структуру дерева."""
        if tree.children_left[node_id] == -1:
            # Листовой узел
            return {
                "type": "leaf",
                "value": float(tree.value[node_id][0][0])
            }
        
        fname = feature_names[tree.feature[node_id]] if tree.feature[node_id] >= 0 else "unknown"
        return {
            "type": "split",
            "feature": fname,
            "threshold": float(tree.threshold[node_id]),
            "left": _extract_tree_node(tree, tree.children_left[node_id], feature_names),
            "right": _extract_tree_node(tree, tree.children_right[node_id], feature_names)
        }
    
    trees = {}
    importances = {}
    
    for i, target in enumerate(target_order):
        dt = model.estimators_[i]
        trees[target] = _extract_tree_node(dt.tree_, 0, feature_order)
        importances[target] = {
            f: float(v) for f, v in zip(feature_order, dt.feature_importances_)
        }
    
    export_data = {
        "model_type": "DecisionTreeRegressor",
        "trees": trees,
        "feature_importances": importances,
        "feature_order": feature_order,
        "target_order": target_order,
        "norm_params": norm_params,
        "metadata": {
            "max_depth": getattr(model.estimators_[0], 'max_depth', None),
            "n_features": len(feature_order),
            "n_targets": len(target_order)
        }
    }
    
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(export_data, f, indent=2, ensure_ascii=False)
    
    return export_data