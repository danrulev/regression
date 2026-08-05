import pandas as pd
from utils.data_loader import load_training_data_raw

X, y, _, targets = load_training_data_raw("export/training_data.csv")
df = pd.concat([X, y], axis=1)

print("\n🔍 КОРРЕЛЯЦИИ С ЦЕЛЕВЫМИ ПЕРЕМЕННЫМИ (Пирсон):")
print("="*60)
for target in targets:
    print(f"\n🎯 {target}:")
    corr = df.corr()[target].drop(target).sort_values(ascending=False)
    # Выводим топ-5 признаков
    for feat, val in corr.head(5).items():
        print(f"   {feat:30s} : {val:.4f}")