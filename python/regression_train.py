#!/usr/bin/env python3
"""
regression_train.py — Обучение модели регрессии для прогноза свойств асфальтобетона.

Использование:
    python regression_train.py
    python regression_train.py --alpha 2.0
    python regression_train.py --no-validate
"""

import argparse
import sys
import json
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import cross_val_predict

# 🔧 АВТОМАТИЧЕСКОЕ ОПРЕДЕЛЕНИЕ ПУТЕЙ
SCRIPT_DIR = Path(__file__).parent.absolute()
PROJECT_ROOT = SCRIPT_DIR.parent

DEFAULT_INPUT = PROJECT_ROOT / 'export' / 'training_data.csv'
DEFAULT_PARAMS = PROJECT_ROOT / 'export' / 'norm_params.json'
DEFAULT_OUTPUT = PROJECT_ROOT / 'export' / 'model_coeffs.json'

sys.path.insert(0, str(SCRIPT_DIR))

from utils.data_loader import load_training_data
from utils.validation import evaluate_model_cv, print_validation_report
from utils.model_export import export_model_for_go


def main():
    parser = argparse.ArgumentParser(description='Train asphalt regression model')
    parser.add_argument('--input', type=str, default=str(DEFAULT_INPUT),
                        help=f'Path to training CSV (default: {DEFAULT_INPUT})')
    parser.add_argument('--params', type=str, default=str(DEFAULT_PARAMS),
                        help=f'Path to normalization params JSON (default: {DEFAULT_PARAMS})')
    parser.add_argument('--output', type=str, default=str(DEFAULT_OUTPUT),
                        help=f'Path to output model JSON (default: {DEFAULT_OUTPUT})')
    parser.add_argument('--alpha', type=float, default=1.0,
                        help='Ridge regularization strength (default: 1.0)')
    parser.add_argument('--no-validate', action='store_true',
                        help='Skip cross-validation')
    
    args = parser.parse_args()
    
    print(f"🚀 Starting training with alpha={args.alpha}")
    print(f"📥 Data: {args.input}")
    print(f"📥 Params: {args.params}")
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
        print("\n💡 Solution: Run 'go run ./cmd/main.go prepare' first to export data")
        return 1
    
    if len(X) < 30:
        print(f"⚠️  Warning: Only {len(X)} samples. Results may be unstable.")
        print("   Consider collecting more data or increasing regularization.")
    
    # 2. Создание модели
    print(f"\n🔧 Creating Ridge model (alpha={args.alpha})...")
    base_model = Ridge(alpha=args.alpha, random_state=42, fit_intercept=True)
    model = MultiOutputRegressor(base_model)
    
    # 3. Обучение
    print("🎓 Training model...")
    model.fit(X, y)
    print("   ✓ Training complete")
    
    # 4. Валидация (кросс-валидация)
        # 4. Валидация (кросс-валидация)
    if not args.no_validate:
        print("\n🔍 Running cross-validation...")
        cv_results = evaluate_model_cv(model, X, y, target_order, n_splits=5)
        print_validation_report(cv_results)
        
        # 📏 Расчет и вывод RMSE по кросс-валидации
        print("\n📏 RMSE (Cross-Validation):")
        
        # Получаем предсказания через кросс-валидацию
        y_pred_cv = cross_val_predict(model, X, y, cv=5)
        
        # Преобразуем в numpy массивы для корректной индексации
        y_np = y.values if hasattr(y, 'values') else np.array(y)
        y_pred_np = y_pred_cv.values if hasattr(y_pred_cv, 'values') else np.array(y_pred_cv)

        for i, target in enumerate(target_order):
            # Вычисляем MSE и берем корень вручную для совместимости со всеми версиями sklearn
            mse = mean_squared_error(y_np[:, i], y_pred_np[:, i])
            rmse = np.sqrt(mse)
            print(f"   {target}: {rmse:.4f}")
            
        # Предупреждение если качество низкое
        for target, metrics in cv_results.items():
            if metrics['r2'] < 0.5:
                print(f"⚠️  Low R² for {target}: {metrics['r2']:.3f}")
                print("   Try: more data, different alpha, or feature engineering")
    else:
        print("\n⏭️  Skipping cross-validation (--no-validate)")
    
    # 5. Экспорт модели для Go
    print(f"\n💾 Exporting model to {args.output}...")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    
    export_data = export_model_for_go(
        model=model,
        feature_order=feature_order,
        target_order=target_order,
        norm_params=norm_params,
        output_path=args.output
    )
    
    # 6. Краткий отчёт
    print("\n" + "✨"*30)
    print("✅ TRAINING COMPLETE")
    print("✨"*30)
    print(f"📊 Model: Ridge (alpha={args.alpha})")
    print(f"📈 Features: {len(feature_order)}")
    print(f"🎯 Targets: {len(target_order)}")
    print(f"💾 Saved: {args.output}")
    print("\n🔄 Next step: Run Go app in predict mode")
    print(f"   $ go run main.go predict")
    print("✨"*30 + "\n")
    
    return 0


if __name__ == '__main__':
    sys.exit(main())