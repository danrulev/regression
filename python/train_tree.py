#!/usr/bin/env python3
"""
train_tree.py — Обучение DecisionTreeRegressor с автоматической нормализацией.

python python/train_tree.py
"""
import argparse
import sys
import json
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import cross_val_predict

SCRIPT_DIR = Path(__file__).parent.absolute()
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.data_loader import load_training_data_raw
from utils.validation import evaluate_model_cv, print_validation_report
from utils.model_export import export_tree_model_for_go


def _extract_tree_node(tree, node_id: int, feature_names: list) -> dict:
    """Рекурсивно извлекает структуру узла дерева решений."""
    if tree.children_left[node_id] == -1:
        # Листовой узел
        return {
            "type": "leaf",
            "value": float(tree.value[node_id][0][0])
        }
    
    feature_idx = tree.feature[node_id]
    fname = feature_names[feature_idx] if feature_idx >= 0 and feature_idx < len(feature_names) else f"feature_{feature_idx}"
    
    return {
        "type": "split",
        "feature": fname,
        "threshold": float(tree.threshold[node_id]),
        "left": _extract_tree_node(tree, tree.children_left[node_id], feature_names),
        "right": _extract_tree_node(tree, tree.children_right[node_id], feature_names)
    }


def main():
    parser = argparse.ArgumentParser(description='Train Decision Tree model')
    parser.add_argument('--input', type=str, default=str(PROJECT_ROOT / 'export' / 'training_data.csv'))
    parser.add_argument('--output', type=str, default=str(PROJECT_ROOT / 'export' / 'model_tree.json'))
    parser.add_argument('--max-depth', type=int, default=6, help='Maximum tree depth')
    parser.add_argument('--min-samples-split', type=int, default=10, help='Min samples to split')
    parser.add_argument('--min-samples-leaf', type=int, default=4, help='Min samples in leaf')
    parser.add_argument('--no-validate', action='store_true', help='Skip cross-validation')
    parser.add_argument('--features', type=str, help='Comma-separated feature columns (optional)')
    parser.add_argument('--targets', type=str, help='Comma-separated target columns (optional)')
    
    args = parser.parse_args()
    
    print(f"🌳 Starting Decision Tree training")
    print(f"📥 Data: {args.input}")
    print(f"📤 Output: {args.output}")
    
    feature_order = args.features.split(',') if args.features else None
    target_order = args.targets.split(',') if args.targets else None
    
    # 1. Загрузка данных
    print("\n📦 Loading data...")
    try:
        X_raw, y, feature_order, target_order = load_training_data_raw(
            args.input, feature_order, target_order
        )
        print(f"   ✓ Loaded {len(X_raw)} samples")
    except Exception as e:
        print(f"❌ Error: {e}")
        return 1
    
    # 2. Нормализация (для дерева не обязательна, но делаем для консистентности с Go)
    print("\n📊 Computing normalization parameters...")
    norm_params = {}
    X_norm_data = np.zeros_like(X_raw.values, dtype=float)
    
    for i, fname in enumerate(feature_order):
        col = X_raw[fname].values
        valid_vals = col[~np.isnan(col)]
        
        if len(valid_vals) == 0:
            mean_val, std_val = 0.0, 1.0
        elif len(valid_vals) == 1:
            mean_val, std_val = valid_vals[0], 1.0
        else:
            mean_val = float(np.mean(valid_vals))
            std_val = float(np.std(valid_vals, ddof=1))
            if std_val < 1e-10:
                std_val = 1.0
        
        norm_params[fname] = {"mean": mean_val, "std": std_val, "method": "zscore"}
        
        for j, val in enumerate(col):
            if np.isnan(val):
                X_norm_data[j, i] = 0.0
            elif std_val > 1e-10:
                X_norm_data[j, i] = (val - mean_val) / std_val
            else:
                X_norm_data[j, i] = val
    
    X_norm = pd.DataFrame(X_norm_data, columns=feature_order)
    print("   ✓ Normalization complete")
    
    # 3. Обучение модели
    print(f"\n🔧 Creating DecisionTree (max_depth={args.max_depth})...")
    base_model = DecisionTreeRegressor(
        max_depth=args.max_depth,
        min_samples_split=args.min_samples_split,
        min_samples_leaf=args.min_samples_leaf,
        random_state=42
    )
    model = MultiOutputRegressor(base_model)
    model.fit(X_norm, y)
    print("   ✓ Training complete")
    
    # 4. Валидация
    if not args.no_validate:
        print("\n🔍 Running cross-validation...")
        cv_results = evaluate_model_cv(model, X_norm, y, target_order, n_splits=5)
        print_validation_report(cv_results)
        
        print("\n📏 CV Metrics:")
        y_pred_cv = cross_val_predict(model, X_norm, y, cv=5)
        for i, target in enumerate(target_order):
            y_true = y.iloc[:, i].values
            y_pred = y_pred_cv[:, i]
            rmse = np.sqrt(mean_squared_error(y_true, y_pred))
            mae = mean_absolute_error(y_true, y_pred)
            r2 = r2_score(y_true, y_pred)
            print(f"   {target}: RMSE={rmse:.4f}, MAE={mae:.4f}, R²={r2:.4f}")
    else:
        print("\n⏭️  Skipping cross-validation")
        y_pred_train = model.predict(X_norm)
        for i, target in enumerate(target_order):
            r2 = r2_score(y.iloc[:, i].values, y_pred_train[:, i])
            print(f"   {target} (train R²): {r2:.4f}")
    
    # 5. Экспорт модели
    print(f"\n💾 Exporting tree model to {args.output}...")
    export_tree_model_for_go(model, feature_order, target_order, norm_params, args.output)
    
    # 6. Итог
    print("\n" + "🌳"*20)
    print("✅ TREE TRAINING COMPLETE")
    print("🌳"*20)
    print(f"📊 Model: DecisionTreeRegressor")
    print(f"🌲 Max depth: {args.max_depth}")
    print(f"📈 Features: {len(feature_order)}")
    print(f"🎯 Targets: {len(target_order)}")
    print(f"💾 Saved: {args.output}")
    print("🌳"*20 + "\n")
    
    return 0


if __name__ == '__main__':
    sys.exit(main())