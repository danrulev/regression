#!/usr/bin/env python3
"""
train_tree.py — Обучение DecisionTreeRegressor.
"""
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
from utils.validation import evaluate_model_cv
from utils.model_export import export_tree_model_for_go


def main():
    input_path = PROJECT_ROOT / 'export' / 'training_data.csv'
    output_path = PROJECT_ROOT / 'export' / 'model_tree.json'
    max_depth = 6
    min_samples_split = 10
    min_samples_leaf = 4
    
    print(f"Starting Decision Tree training")
    print(f"Data: {input_path}")
    print(f"Output: {output_path}")
    
    # Загрузка данных
    print("\nLoading data...")
    X_raw, y, feature_order, target_order = load_training_data_raw(str(input_path))
    print(f"Loaded {len(X_raw)} samples")
    
    # Нормализация
    print("\nComputing normalization parameters...")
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
    print("Normalization complete")
    
    # Обучение модели
    print(f"\nCreating DecisionTree (max_depth={max_depth})...")
    base_model = DecisionTreeRegressor(
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        random_state=42
    )
    model = MultiOutputRegressor(base_model)
    model.fit(X_norm, y)
    print("Training complete")
    
    # Валидация
    print("\nRunning cross-validation...")
    cv_results = evaluate_model_cv(model, X_norm, y, target_order, n_splits=5)
    
    print("\nCV Metrics:")
    y_pred_cv = cross_val_predict(model, X_norm, y, cv=5)
    for i, target in enumerate(target_order):
        y_true = y.iloc[:, i].values
        y_pred = y_pred_cv[:, i]
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        print(f"   {target}: RMSE={rmse:.4f}, MAE={mae:.4f}, R²={r2:.4f}")
    
    # Экспорт модели
    print(f"\nExporting tree model to {output_path}...")
    export_tree_model_for_go(model, feature_order, target_order, norm_params, str(output_path))
    
    print("\n" + "="*40)
    print("TREE TRAINING COMPLETE")
    print("="*40)
    print(f"Model: DecisionTreeRegressor")
    print(f"Max depth: {max_depth}")
    print(f"Features: {len(feature_order)}")
    print(f"Targets: {len(target_order)}")
    print(f"Saved: {output_path}")
    print("="*40 + "\n")
    
    return 0


if __name__ == '__main__':
    sys.exit(main())