#!/usr/bin/env python3
"""
train_tree.py — Обучение модели дерева решений для прогноза свойств асфальтобетона.

Использование:
    python train_tree.py
    python train_tree.py --max-depth 8 --min-samples-split 5
    python train_tree.py --no-validate
"""

import argparse
import sys
import json
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import cross_val_predict

# 🔧 АВТОМАТИЧЕСКОЕ ОПРЕДЕЛЕНИЕ ПУТЕЙ
SCRIPT_DIR = Path(__file__).parent.absolute()
PROJECT_ROOT = SCRIPT_DIR.parent

DEFAULT_INPUT = PROJECT_ROOT / 'export' / 'training_data.csv'
DEFAULT_PARAMS = PROJECT_ROOT / 'export' / 'norm_params.json'
DEFAULT_OUTPUT = PROJECT_ROOT / 'export' / 'tree_model.json'

sys.path.insert(0, str(SCRIPT_DIR))

from utils.data_loader import load_training_data
from utils.validation import evaluate_model_cv, print_validation_report


# 🔧 Вспомогательная функция: рекурсивный экспорт дерева в JSON
def _extract_tree_node(tree, node_id, feature_names):
    """Преобразует узел sklearn.tree в вложенный dict для Go"""
    if tree.children_left[node_id] == -1:  # Листовой узел
        return {
            "type": "leaf",
            "value": float(tree.value[node_id][0][0])  # Скалярное значение
        }
    
    feature_idx = tree.feature[node_id]
    fname = feature_names[feature_idx] if feature_idx >= 0 else "unknown"
    threshold = float(tree.threshold[node_id])
    
    return {
        "type": "split",
        "feature": fname,
        "threshold": threshold,
        "left": _extract_tree_node(tree, tree.children_left[node_id], feature_names),
        "right": _extract_tree_node(tree, tree.children_right[node_id], feature_names)
    }


def export_tree_for_go(
    model: MultiOutputRegressor,
    feature_order: list,
    target_order: list,
    norm_params: dict,
    output_path: str
):
    """Экспортирует ансамбль деревьев в единый JSON"""
    trees = {}
    importances = {}
    
    for i, target in enumerate(target_order):
        dt = model.estimators_[i]
        trees[target] = _extract_tree_node(dt.tree_, 0, feature_order)
        # Важность признаков для текущего таргета
        importances[target] = {
            fname: float(imp) 
            for fname, imp in zip(feature_order, dt.feature_importances_)
        }
    
    export_data = {
        "model_type": "DecisionTreeRegressor",
        "norm_params": norm_params,
        "feature_order": feature_order,
        "target_order": target_order,
        "trees": trees,
        "feature_importances": importances
    }
    
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(export_data, f, indent=2, ensure_ascii=False)
        
    return export_data


def main():
    parser = argparse.ArgumentParser(description='Train asphalt decision tree model')
    parser.add_argument('--input', type=str, default=str(DEFAULT_INPUT))
    parser.add_argument('--params', type=str, default=str(DEFAULT_PARAMS))
    parser.add_argument('--output', type=str, default=str(DEFAULT_OUTPUT))
    
    # 🔧 Гиперпараметры дерева
    parser.add_argument('--max-depth', type=int, default=6,
                        help='Max tree depth (default: 6)')
    parser.add_argument('--min-samples-split', type=int, default=10,
                        help='Min samples to split node (default: 10)')
    parser.add_argument('--min-samples-leaf', type=int, default=4,
                        help='Min samples at leaf (default: 4)')
                        
    parser.add_argument('--no-validate', action='store_true')
    
    args = parser.parse_args()
    
    print(f"🌳 Starting Decision Tree training")
    print(f"   max_depth={args.max_depth}, min_samples_split={args.min_samples_split}")
    print(f"   min_samples_leaf={args.min_samples_leaf}")
    print(f"📥 Data: {args.input}")
    print(f"📤 Output: {args.output}")
    
    # 1. Загрузка данных
    print("\n📦 Loading data...")
    try:
        X, y, norm_params, feature_order, target_order = load_training_data(
            args.input, args.params
        )
        print(f"   ✓ Loaded {len(X)} samples, {len(feature_order)} features")
        print(f"   ✓ Targets: {target_order}")
    except FileNotFoundError as e:
        print(f"❌ Error: {e}")
        return 1
    
    if len(X) < 30:
        print(f"⚠️  Warning: Small dataset. Consider increasing min_samples_leaf or using Ridge.")
    
    # 2. Создание модели
    print(f"\n🔧 Creating Decision Tree Regressor...")
    base_model = DecisionTreeRegressor(
        max_depth=args.max_depth,
        min_samples_split=args.min_samples_split,
        min_samples_leaf=args.min_samples_leaf,
        random_state=42
    )
    model = MultiOutputRegressor(base_model)
    
    # 3. Обучение
    print("🎓 Training model...")
    model.fit(X, y)
    print("   ✓ Training complete")
    
    # 📊 Вывод важности признаков (заменяет интерпретацию коэффициентов)
    print("\n🔍 Feature Importances (averaged across targets):")
    avg_importance = np.mean([est.feature_importances_ for est in model.estimators_], axis=0)
    sorted_idx = np.argsort(avg_importance)[::-1]
    for idx in sorted_idx:
        fname = feature_order[idx]
        imp = avg_importance[idx]
        bar = "█" * int(imp * 40)
        print(f"   {fname:<20} {imp:.3f} {bar}")
    
    # 4. Валидация
    if not args.no_validate:
        print("\n🔍 Running cross-validation...")
        cv_results = evaluate_model_cv(model, X, y, target_order, n_splits=5)
        print_validation_report(cv_results)
        
        print("\n📏 RMSE (Cross-Validation):")
        y_pred_cv = cross_val_predict(model, X, y, cv=5)
        y_np = y.values if hasattr(y, 'values') else np.array(y)
        y_pred_np = y_pred_cv.values if hasattr(y_pred_cv, 'values') else np.array(y_pred_cv)

        for i, target in enumerate(target_order):
            mse = mean_squared_error(y_np[:, i], y_pred_np[:, i])
            rmse = np.sqrt(mse)
            print(f"   {target}: {rmse:.4f}")
            
        for target, metrics in cv_results.items():
            if metrics['r2'] < 0.5:
                print(f"⚠️  Low R² for {target}: {metrics['r2']:.3f}")
                print("   Try: reduce max_depth, increase min_samples_leaf, or use Ridge.")
    else:
        print("\n⏭️  Skipping cross-validation (--no-validate)")
    
    # 5. Экспорт модели для Go
    print(f"\n💾 Exporting tree model to {args.output}...")
    export_data = export_tree_for_go(
        model=model,
        feature_order=feature_order,
        target_order=target_order,
        norm_params=norm_params,
        output_path=args.output
    )
    
    # 6. Отчёт
    print("\n" + "✨"*30)
    print("✅ TREE TRAINING COMPLETE")
    print("✨"*30)
    print(f"🌳 Model: DecisionTree (depth={args.max_depth})")
    print(f"📈 Features: {len(feature_order)}")
    print(f"🎯 Targets: {len(target_order)}")
    print(f"💾 Saved: {args.output}")
    print("\n🔄 Next step: Update Go service for tree traversal inference")
    print(f"   (See export JSON structure in {args.output})")
    print("✨"*30 + "\n")
    
    return 0


if __name__ == '__main__':
    sys.exit(main())