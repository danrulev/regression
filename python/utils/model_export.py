#!/usr/bin/env python3
"""
utils/model_export.py — Экспорт модели Decision Tree в JSON для Go-сервиса.
"""
import json
from pathlib import Path
from typing import Dict, List, Any
from sklearn.multioutput import MultiOutputRegressor


def export_tree_model_for_go(
    model: MultiOutputRegressor,
    feature_order: List[str],
    target_order: List[str],
    norm_params: Dict,
    output_path: str
) -> Dict:
    """
    Экспортирует Decision Tree модель в формате для Go.
    """
    def extract_tree_node(tree, node_id: int, feature_names: list) -> Dict:
        """Рекурсивно извлекает структуру узла дерева решений."""
        if tree.children_left[node_id] == -1:
            return {"type": "leaf", "value": float(tree.value[node_id][0][0])}
        
        feature_idx = tree.feature[node_id]
        fname = feature_names[feature_idx] if 0 <= feature_idx < len(feature_names) else f"feature_{feature_idx}"
        
        return {
            "type": "split",
            "feature": fname,
            "threshold": float(tree.threshold[node_id]),
            "left": extract_tree_node(tree, tree.children_left[node_id], feature_names),
            "right": extract_tree_node(tree, tree.children_right[node_id], feature_names)
        }
    
    trees = {}
    for j, target in enumerate(target_order):
        tree_estimator = model.estimators_[j]
        trees[target] = extract_tree_node(tree_estimator.tree_, 0, feature_order)
    
    export_data = {
        "model_type": "DecisionTreeRegressor",
        "trees": trees,
        "feature_order": feature_order,
        "target_order": target_order,
        "norm_params": norm_params,
        "metadata": {
            "n_features": len(feature_order),
            "n_targets": len(target_order)
        }
    }
    
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(export_data, f, indent=2, ensure_ascii=False)
        
    return export_data