#!/usr/bin/env python3
"""
analyze_features.py — Анализ важности признаков для каждого таргета
"""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

SCRIPT_DIR = Path(__file__).parent.absolute()
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.data_loader import load_training_data_raw

TARGETS = ['max_density', 'bulk_density', 'water_resistance', 'rut_depth_mm']

def main():
    csv_path = PROJECT_ROOT / 'export' / 'training_data.csv'
    X_raw, y, feature_order, _ = load_training_data_raw(csv_path, target_order=TARGETS)
    X_raw = X_raw.fillna(0.0)
    
    print("=" * 80)
    print("🔍 АНАЛИЗ ВАЖНОСТИ ПРИЗНАКОВ ДЛЯ КАЖДОГО ТАРГЕТА")
    print("=" * 80)
    
    # Обучаем RandomForest для быстрой оценки важности
    rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_raw, y)
    
    # Для каждого таргета выводим топ признаков
    for i, target in enumerate(TARGETS):
        importances = rf.estimators_[i].feature_importances_
        feature_imp = list(zip(feature_order, importances))
        feature_imp.sort(key=lambda x: x[1], reverse=True)
        
        print(f"\n🎯 {target}:")
        print("-" * 60)
        for fname, imp in feature_imp[:10]:  # Топ-10
            bar = "█" * int(imp * 50)
            print(f"   {fname:25s} | {imp:.4f} | {bar}")
        
        # Корреляции
        print(f"\n   📊 Топ корреляции с {target}:")
        correlations = X_raw.corrwith(y[target]).abs().sort_values(ascending=False)
        for fname, corr in correlations.head(7).items():
            print(f"      {fname:25s} | r = {corr:.4f}")
    
    print("\n" + "=" * 80)

if __name__ == '__main__':
    main()