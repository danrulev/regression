#!/usr/bin/env python3
"""
predict.py — Тестовый прогноз с использованием обученной модели.
"""

import json
import argparse
import sys
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.multioutput import MultiOutputRegressor

sys.path.append(str(Path(__file__).parent))
from utils.data_loader import load_training_data, load_sample_for_prediction


def load_model(model_path: str):
    """Загружает модель из экспортированного JSON (для тестов)"""
    with open(model_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Восстанавливаем модель
    model = MultiOutputRegressor(Ridge(alpha=data['metadata']['alpha']))
    
    # Manual fit с известными коэффициентами (для тестов)
    # В реальности в Go мы считаем вручную: y = intercept + X @ coef
    return data


def predict_sample(
    model_data: dict,
    sample_features: dict
) -> dict:
    """Делает прогноз для одного образца"""
    # Нормализация
    X = load_sample_for_prediction(
        sample_features,
        model_data['norm_params'],
        model_data['feature_order']
    )
    
    # Предсказание: Y = intercept + X @ coef
    predictions = {}
    for target in model_data['target_order']:
        value = model_data['intercept'][target]
        for fname in model_data['feature_order']:
            coef = model_data['coefficients'][fname][target]
            value += coef * X[fname].iloc[0]
        predictions[target] = value
    
    return predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='../export/model_coeffs.json')
    parser.add_argument('--sample', type=str, help='JSON file with sample features')
    args = parser.parse_args()
    
    # Загружаем модель
    model_data = load_model(args.model)
    print(f"✓ Loaded model: {model_data['metadata']['model_type']}")
    
    # Если указан файл с образцом — делаем прогноз
    if args.sample:
        with open(args.sample, 'r') as f:
            sample = json.load(f)
        
        predictions = predict_sample(model_data, sample)
        
        print("\n🔮 Prediction:")
        for target, value in predictions.items():
            unit = {'strength_mpa': 'MPa', 'density_gcm3': 'g/cm³', 'water_resistance': 'coef'}.get(target, '')
            print(f"   {target}: {value:.4f} {unit}")
    else:
        print("\n💡 Usage: python predict.py --sample sample.json")
    
    return 0


if __name__ == '__main__':
    sys.exit(main())