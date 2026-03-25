package service

import (
	"encoding/json"
	"fmt"
	"os"
	"regression/internal/models"
)

// PredictionModel структура загруженной модели
type PredictionModel struct {
	Intercept    map[string]float64            `json:"intercept"`
	Coefficients map[string]map[string]float64 `json:"coefficients"`
	FeatureOrder []string                      `json:"feature_order"`
	TargetOrder  []string                      `json:"target_order"`
	NormParams   map[string]NormParam          `json:"norm_params"`
}

// NormParam параметры нормализации
type NormParam struct {
	Mean   float64 `json:"mean"`
	Std    float64 `json:"std"`
	Method string  `json:"method,omitempty"` // 🔧 omitempty + дефолт в коде
}

// LoadPredictionModel загружает модель из JSON
func LoadPredictionModel(filepath string) (*PredictionModel, error) {
	data, err := os.ReadFile(filepath)
	if err != nil {
		return nil, fmt.Errorf("read model file: %w", err)
	}

	var model PredictionModel
	if err := json.Unmarshal(data, &model); err != nil {
		return nil, fmt.Errorf("parse model: %w", err)
	}

	// 🔧 Проверка что параметры нормализации загрузились
	if len(model.NormParams) == 0 {
		return nil, fmt.Errorf("norm_params not loaded from JSON")
	}

	fmt.Printf("🔍 DEBUG: Loaded %d norm params\n", len(model.NormParams))
	fmt.Printf("🔍 DEBUG: Sample param (bitumen_mass): %+v\n", model.NormParams["bitumen_mass"])

	return &model, nil
}

// Predict предсказывает свойства для образца
// service/prediction.go
func (m *PredictionModel) Predict(sample *models.ExportFullSample, debug bool) (map[string]float64, error) {
	// 1. Извлекаем признаки
	features, err := extractFeatures(sample)
	if err != nil {
		return nil, fmt.Errorf("extract features: %w", err)
	}

	// 🔧 Отладка: логгируем сырые признаки
	if debug {
		fmt.Printf("🔍 DEBUG: Raw features for sample %d:\n", sample.Sample.ID)
		for _, fname := range m.FeatureOrder {
			fmt.Printf("   %s: %.4f\n", fname, features[fname])
		}
	}

	// 2. Нормализуем признаки (ОБЯЗАТЕЛЬНО!)
	normalized := make(map[string]float64, len(features))
	for fname, value := range features {
		param, ok := m.NormParams[fname]
		if !ok {
			normalized[fname] = value
			continue
		}

		if param.Std > 1e-10 {
			normalized[fname] = (value - param.Mean) / param.Std
		} else {
			normalized[fname] = value
		}
	}

	// 🔧 Отладка: логгируем нормализованные признаки
	if debug {
		fmt.Printf("🔍 DEBUG: Normalized features:\n")
		for _, fname := range m.FeatureOrder {
			fmt.Printf("   %s: %.4f\n", fname, normalized[fname])
		}
	}

	// 3. Вычисляем прогноз
	predictions := make(map[string]float64, len(m.TargetOrder))
	for _, target := range m.TargetOrder {
		value := m.Intercept[target]

		for _, fname := range m.FeatureOrder {
			fval := normalized[fname]
			if targetCoefs, ok := m.Coefficients[fname]; ok {
				if coef, ok := targetCoefs[target]; ok {
					value += coef * fval
				}
			}
		}
		predictions[target] = value
	}

	// 🔧 Отладка: логгируем коэффициенты для одного таргета
	if debug {
		fmt.Printf("🔍 DEBUG: Prediction for %s:\n", m.TargetOrder[0])
		fmt.Printf("   intercept: %.4f\n", m.Intercept[m.TargetOrder[0]])
		for i, fname := range m.FeatureOrder {
			if i >= 5 {
				break
			} // только первые 5
			coef := m.Coefficients[fname][m.TargetOrder[0]]
			fmt.Printf("   + %.4f * %.4f = %.4f\n", coef, normalized[fname], coef*normalized[fname])
		}
	}

	return predictions, nil
}

// extractFeatures извлекает признаки из образца (аналог flattenSample)
func extractFeatures(sample *models.ExportFullSample) (map[string]float64, error) {
	features := make(map[string]float64)

	var totalMass, bitumenMass, aggregateMass, fillerMass, modifierMass float64
	var bitumenDensity, aggregateDensity float64
	modifierActivityWeighted := 0.0

	// Map для коэффициентов активности
	coefMap := make(map[int64]float64)
	for _, coef := range sample.Coefficients {
		coefMap[coef.IngredientID] = coef.ActivityCoef
	}

	for _, comp := range sample.Recipe {
		totalMass += comp.MassKg

		// 🔧 Переключаемся по CategoryID, а не IngredientID
		switch comp.CategoryID {
		case 1: // aggregate (щебень, песок)
			aggregateMass += comp.MassKg
			if comp.Density != nil {
				aggregateDensity = *comp.Density
			}
		case 2: // binder (битум)
			bitumenMass += comp.MassKg
			if comp.Density != nil {
				bitumenDensity = *comp.Density
			}
		case 3: // filler (мин. порошок)
			fillerMass += comp.MassKg
		case 4: // modifier (зола, сера, шлак и т.д.)
			modifierMass += comp.MassKg
			if actCoef, ok := coefMap[comp.IngredientID]; ok {
				modifierActivityWeighted += comp.MassKg * actCoef
			}
		}
	}

	// Массовые признаки
	features["total_mass"] = totalMass
	features["bitumen_mass"] = bitumenMass
	features["aggregate_mass"] = aggregateMass
	features["filler_mass"] = fillerMass
	features["modifier_mass"] = modifierMass

	// Отношения
	if totalMass > 0 {
		features["bitumen_ratio"] = bitumenMass / totalMass
		features["modifier_ratio"] = modifierMass / totalMass
	}

	// Активность модификатора
	if modifierMass > 0 {
		features["modifier_activity"] = modifierActivityWeighted / modifierMass
	} else {
		features["modifier_activity"] = 0
	}

	// Плотности
	if bitumenDensity > 0 {
		features["bitumen_density"] = bitumenDensity
	}
	if aggregateDensity > 0 {
		features["aggregate_density"] = aggregateDensity
	}

	// Гранулометрия
	features["sieve_0071"] = sample.Granulometric.Sieve0071
	features["sieve_0315"] = sample.Granulometric.Sieve0315
	features["sieve_0630"] = sample.Granulometric.Sieve0630
	features["sieve_2500"] = sample.Granulometric.Sieve2500
	features["sieve_5000"] = sample.Granulometric.Sieve5000
	features["sieve_10000"] = sample.Granulometric.Sieve10000

	return features, nil
}
