#!/usr/bin/env python3
"""
diagnose_data.py — Глубокая диагностика данных для научной статьи.
Анализирует:
1. Мультиколлинеарность (VIF - Variance Inflation Factor)
2. Выбросы по каждому таргету
3. Распределение признаков
"""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from scipy import stats

SCRIPT_DIR = Path(__file__).parent.absolute()
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.data_loader import load_training_data_raw


def calculate_vif(X: pd.DataFrame) -> pd.DataFrame:
    """
    Вычисляет Variance Inflation Factor для каждого признака.
    VIF > 5 — умеренная мультиколлинеарность
    VIF > 10 — сильная мультиколлинеарность (проблема!)
    """
    vif_data = []
    X_clean = X.dropna()
    
    for col in X_clean.columns:
        # X как таргет, остальные признаки как фичи
        X_others = X_clean.drop(columns=[col])
        y_col = X_clean[col]
        
        # Обучаем линейную регрессию
        model = LinearRegression()
        model.fit(X_others, y_col)
        r_squared = model.score(X_others, y_col)
        
        # VIF = 1 / (1 - R²)
        vif = 1 / (1 - r_squared) if r_squared < 1 else np.inf
        
        vif_data.append({
            'feature': col,
            'VIF': vif,
            'R²': r_squared
        })
    
    return pd.DataFrame(vif_data).sort_values('VIF', ascending=False)


def detect_outliers_iqr(df: pd.DataFrame, columns: list) -> dict:
    """
    Обнаруживает выбросы методом IQR (Interquartile Range).
    Выброс = значение за пределами [Q1 - 1.5*IQR, Q3 + 1.5*IQR]
    """
    outliers = {}
    for col in columns:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outlier_mask = (df[col] < lower_bound) | (df[col] > upper_bound)
        outliers[col] = {
            'count': outlier_mask.sum(),
            'percentage': (outlier_mask.sum() / len(df)) * 100,
            'indices': df[outlier_mask].index.tolist()
        }
    
    return outliers


def main():
    print("=" * 80)
    print("🔬 ГЛУБОКАЯ ДИАГНОСТИКА ДАННЫХ ДЛЯ НАУЧНОЙ СТАТЬИ")
    print("=" * 80)
    
    X, y, feature_order, target_order = load_training_data_raw(
        str(PROJECT_ROOT / 'export' / 'training_data.csv')
    )
    
    print(f"\n📊 Dataset: {len(X)} samples, {len(feature_order)} features, {len(target_order)} targets")
    
    # =========================================================================
    # 1. МУЛЬТИКОЛЛИНЕАРНОСТЬ (VIF)
    # =========================================================================
    print("\n" + "=" * 80)
    print("1️⃣  МУЛЬТИКОЛЛИНЕАРНОСТЬ (Variance Inflation Factor)")
    print("=" * 80)
    print("VIF > 5: умеренная коллинеарность | VIF > 10: сильная коллинеарность")
    print()
    
    vif_df = calculate_vif(X)
    print(vif_df.to_string(index=False))
    
    high_vif = vif_df[vif_df['VIF'] > 10]
    if len(high_vif) > 0:
        print(f"\n⚠️  НАЙДЕНО {len(high_vif)} ПРИЗНАКОВ С СИЛЬНОЙ МУЛЬТИКОЛЛИНЕАРНОСТЬЮ:")
        for _, row in high_vif.iterrows():
            print(f"   {row['feature']:30s} VIF={row['VIF']:.2f}")
        print("\n💡 Рекомендация: Рассмотрите удаление этих признаков или PCA")
    
    # =========================================================================
    # 2. ВЫБРОСЫ ПО ЦЕЛЕВЫМ ПЕРЕМЕННЫМ
    # =========================================================================
    print("\n" + "=" * 80)
    print("2️⃣  ВЫБРОСЫ В ЦЕЛЕВЫХ ПЕРЕМЕННЫХ (метод IQR)")
    print("=" * 80)
    
    outliers = detect_outliers_iqr(y, target_order)
    
    all_outlier_indices = set()
    for target, info in outliers.items():
        print(f"\n🎯 {target}:")
        print(f"   Выбросов: {info['count']} ({info['percentage']:.1f}%)")
        if info['count'] > 0:
            print(f"   Индексы: {info['indices'][:10]}{'...' if len(info['indices']) > 10 else ''}")
        all_outlier_indices.update(info['indices'])
    
    print(f"\n📊 ВСЕГО УНИКАЛЬНЫХ ОБРАЗЦОВ С ВЫБРОСАМИ: {len(all_outlier_indices)} из {len(y)} ({len(all_outlier_indices)/len(y)*100:.1f}%)")
    
    if len(all_outlier_indices) > 0:
        print(f"   Индексы: {sorted(all_outlier_indices)[:20]}{'...' if len(all_outlier_indices) > 20 else ''}")
    
    # =========================================================================
    # 3. СТАТИСТИКА ПРИЗНАКОВ
    # =========================================================================
    print("\n" + "=" * 80)
    print("3️⃣  СТАТИСТИКА ПРИЗНАКОВ")
    print("=" * 80)
    
    stats_df = pd.DataFrame({
        'feature': feature_order,
        'mean': X.mean(),
        'std': X.std(),
        'min': X.min(),
        'max': X.max(),
        'zero_pct': (X == 0).mean() * 100,
        'nan_pct': X.isna().mean() * 100
    })
    
    print(stats_df.to_string(index=False))
    
    # =========================================================================
    # 4. КОРРЕЛЯЦИОННАЯ МАТРИЦА ПРИЗНАКОВ
    # =========================================================================
    print("\n" + "=" * 80)
    print("4️⃣  СИЛЬНЫЕ КОРРЕЛЯЦИИ МЕЖДУ ПРИЗНАКАМИ (|r| > 0.7)")
    print("=" * 80)
    
    corr_matrix = X.corr()
    strong_correlations = []
    
    for i in range(len(feature_order)):
        for j in range(i + 1, len(feature_order)):
            r = corr_matrix.iloc[i, j]
            if abs(r) > 0.7:
                strong_correlations.append({
                    'feature1': feature_order[i],
                    'feature2': feature_order[j],
                    'correlation': r
                })
    
    if strong_correlations:
        corr_df = pd.DataFrame(strong_correlations).sort_values('correlation', key=abs, ascending=False)
        print(corr_df.to_string(index=False))
        print(f"\n⚠️  Найдено {len(strong_correlations)} пар сильно коррелированных признаков")
    else:
        print("✅ Сильных корреляций между признаками не найдено")
    
    # =========================================================================
    # 5. ИТОГОВЫЕ РЕКОМЕНДАЦИИ
    # =========================================================================
    print("\n" + "=" * 80)
    print("5️⃣  ИТОГОВЫЕ РЕКОМЕНДАЦИИ")
    print("=" * 80)
    
    if len(high_vif) > 0:
        print("❌ Мультиколлинеарность: Используйте Ridge/Lasso или PCA")
    
    if len(all_outlier_indices) > len(y) * 0.1:
        print(f"❌ Много выбросов ({len(all_outlier_indices)}): Используйте RobustScaler или удалите выбросы")
    
    if len(strong_correlations) > 5:
        print("❌ Много коррелированных признаков: Рассмотрите feature selection")
    
    print("\n✅ Диагностика завершена")


if __name__ == '__main__':
    main()