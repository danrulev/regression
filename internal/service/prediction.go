package service

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
	"os"
	"regression/internal/models"
	"regression/internal/repository"
)

// ============================================================================
// 🔀 УНИВЕРСАЛЬНАЯ МОДЕЛЬ: поддержка Ridge и DecisionTree
// ============================================================================

// ModelType перечисление типов моделей
type ModelType string

const (
	ModelTypeRidge        ModelType = "Ridge"
	ModelTypeDecisionTree ModelType = "DecisionTreeRegressor"
)

// TreeNode рекурсивная структура узла дерева решений
type TreeNode struct {
	Type      string    `json:"type"` // "split" | "leaf"
	Feature   string    `json:"feature,omitempty"`
	Threshold float64   `json:"threshold,omitempty"`
	Left      *TreeNode `json:"left,omitempty"`
	Right     *TreeNode `json:"right,omitempty"`
	Value     float64   `json:"value,omitempty"` // только для листов
}

// NormParam параметры нормализации (общие для всех моделей)
type NormParam struct {
	Mean   float64 `json:"mean"`
	Std    float64 `json:"std"`
	Method string  `json:"method,omitempty"`
}

// PredictionModel универсальная структура загруженной модели
type PredictionModel struct {
	ModelType ModelType `json:"model_type"`

	// 🔹 Для линейной регрессии (Ridge)
	Intercept    map[string]float64            `json:"intercept,omitempty"`
	Coefficients map[string]map[string]float64 `json:"coefficients,omitempty"`

	// 🔹 Для дерева решений
	Trees              map[string]*TreeNode          `json:"trees,omitempty"`
	FeatureImportances map[string]map[string]float64 `json:"feature_importances,omitempty"`

	// 🔹 Общие поля
	FeatureOrder []string             `json:"feature_order"`
	TargetOrder  []string             `json:"target_order"`
	NormParams   map[string]NormParam `json:"norm_params"`

	repo *repository.Repository
}

// LoadPredictionModel загружает модель из JSON с автоопределением типа
func LoadPredictionModel(filepath string, repo *repository.Repository) (*PredictionModel, error) {
	data, err := os.ReadFile(filepath)
	if err != nil {
		return nil, fmt.Errorf("read model file: %w", err)
	}

	var model PredictionModel
	if err := json.Unmarshal(data, &model); err != nil {
		return nil, fmt.Errorf("parse model JSON: %w", err)
	}

	// 🔧 Валидация обязательных полей
	if len(model.NormParams) == 0 {
		return nil, fmt.Errorf("norm_params not loaded from JSON")
	}
	if len(model.FeatureOrder) == 0 || len(model.TargetOrder) == 0 {
		return nil, fmt.Errorf("feature_order or target_order missing")
	}

	// 🔧 Автоопределение типа модели по наличию полей
	if model.ModelType == "" {
		if len(model.Coefficients) > 0 {
			model.ModelType = ModelTypeRidge
		} else if len(model.Trees) > 0 {
			model.ModelType = ModelTypeDecisionTree
		} else {
			return nil, fmt.Errorf("cannot detect model type: missing coefficients and trees")
		}
	}

	// 🔧 Валидация структуры в зависимости от типа
	switch model.ModelType {
	case ModelTypeRidge:
		if model.Intercept == nil || model.Coefficients == nil {
			return nil, fmt.Errorf("Ridge model requires intercept and coefficients")
		}
	case ModelTypeDecisionTree:
		if model.Trees == nil {
			return nil, fmt.Errorf("DecisionTree model requires trees structure")
		}
	default:
		return nil, fmt.Errorf("unsupported model type: %s", model.ModelType)
	}

	// 🔧 Валидация: все признаки из FeatureOrder должны быть в NormParams
	for _, fname := range model.FeatureOrder {
		if _, ok := model.NormParams[fname]; !ok {
			log.Printf("⚠️  Warning: feature '%s' in FeatureOrder but not in NormParams", fname)
		}
	}

	log.Printf("🔍 Loaded model: %s (targets: %v, features: %d)",
		model.ModelType, model.TargetOrder, len(model.FeatureOrder))
	log.Printf("🔍 Norm params: %d entries", len(model.NormParams))

	model.repo = repo
	return &model, nil
}

// Predict универсальный метод прогноза — маршрутизирует по типу модели
func (m *PredictionModel) Predict(ctx context.Context, req models.PredictRequest, debug bool) (map[string]float64, error) {
	// 0. Обогащение рецептуры (общее для всех моделей)
	enrichedRecipe, err := enrichRecipe(ctx, m.repo, req.Recipe)
	if err != nil {
		return nil, fmt.Errorf("enrich recipe: %w", err)
	}

	sample := &models.ExportFullSample{
		Sample: models.Sample{
			ID:   -1,
			Name: "prediction_request",
		},
		Recipe:        enrichedRecipe,
		Granulometric: req.Granulometric,
	}

	// 1. Извлечение признаков (общая функция)
	features, err := extractFeatures(sample)
	if err != nil {
		return nil, fmt.Errorf("extract features: %w", err)
	}

	if debug {
		log.Printf("🔍 DEBUG: Raw features:")
		for _, fname := range m.FeatureOrder {
			val, ok := features[fname]
			if !ok {
				log.Printf("   %s: <MISSING>", fname)
			} else {
				log.Printf("   %s: %.4f", fname, val)
			}
		}
	}

	// 2. Нормализация (ОБЯЗАТЕЛЬНО — пороги дерева обучены на X_norm!)
	normalized := make(map[string]float64, len(m.FeatureOrder))
	for _, fname := range m.FeatureOrder {
		value, exists := features[fname]
		if !exists {
			return nil, fmt.Errorf("feature '%s' not found in extracted features", fname)
		}

		param, ok := m.NormParams[fname]
		if !ok {
			// Если параметра нормализации нет — используем как есть (логгируем предупреждение)
			log.Printf("⚠️  Warning: no norm param for feature '%s', using raw value", fname)
			normalized[fname] = value
			continue
		}

		if param.Std > 1e-10 {
			normalized[fname] = (value - param.Mean) / param.Std
		} else {
			// Если std ≈ 0, признак константный — используем сырое значение
			normalized[fname] = value
		}
	}

	if debug {
		log.Printf("🔍 DEBUG: Normalized features:")
		for _, fname := range m.FeatureOrder {
			log.Printf("   %s: %.4f", fname, normalized[fname])
		}
	}

	// 3. Прогноз — выбор алгоритма по типу модели
	var predictions map[string]float64
	switch m.ModelType {
	case ModelTypeRidge:
		predictions, err = m.predictLinear(normalized, debug)
	case ModelTypeDecisionTree:
		predictions, err = m.predictTree(normalized, debug)
	default:
		return nil, fmt.Errorf("unknown model type: %s", m.ModelType)
	}
	if err != nil {
		return nil, err
	}

	// 4. 🔧 Sanity check: проверка на физическую осмысленность
	//    (защита от аномалий из-за рассинхрона нормализации)
	// 🔧 ОБНОВЛЕНО: границы для 7 новых таргетов по ГОСТ Р 58406.2-2020
	physicalBounds := map[string][2]float64{
		"max_density":      {2.3, 2.6},
		"bulk_density":     {2.2, 2.5},
		"air_voids":        {1.5, 6.0},
		"vma":              {10.0, 20.0},
		"vfb":              {60.0, 90.0},
		"rut_depth":        {0.0, 10.0},
		"water_resistance": {0.7, 1.0},
	}

	for target, pred := range predictions {
		if bounds, ok := physicalBounds[target]; ok {
			if pred < bounds[0] || pred > bounds[1] {
				log.Printf("⚠️  WARNING: Prediction for %s = %.4f is outside physical bounds [%.2f, %.2f]",
					target, pred, bounds[0], bounds[1])
			}
		}
	}

	return predictions, nil
}

// predictLinear прогноз через линейную формулу: y = b₀ + Σ(wⱼ·xⱼ)
func (m *PredictionModel) predictLinear(normalized map[string]float64, debug bool) (map[string]float64, error) {
	predictions := make(map[string]float64, len(m.TargetOrder))

	for _, target := range m.TargetOrder {
		// Начинаем с intercept (свободный член)
		intercept, ok := m.Intercept[target]
		if !ok {
			return nil, fmt.Errorf("intercept not found for target: %s", target)
		}
		value := intercept

		// 🔧 КРИТИЧНО: идём СТРОГО по FeatureOrder, как при обучении
		for _, fname := range m.FeatureOrder {
			fval, exists := normalized[fname]
			if !exists {
				return nil, fmt.Errorf("normalized feature '%s' not found for target %s", fname, target)
			}

			targetCoefs, ok := m.Coefficients[fname]
			if !ok {
				continue
			}
			coef, ok := targetCoefs[target]
			if !ok {
				continue
			}

			contribution := coef * fval
			value += contribution

			if debug && target == m.TargetOrder[0] {
				if abs(contribution) > 0.01 {
					log.Printf("   [%s] %.4f * %.4f = %.4f", fname, fval, coef, contribution)
				}
			}
		}
		predictions[target] = value
	}

	if debug {
		log.Printf("🔍 DEBUG: Linear predictions: %v", predictions)
	}

	return predictions, nil
}

// predictTree прогноз через рекурсивный обход дерева
func (m *PredictionModel) predictTree(normalized map[string]float64, debug bool) (map[string]float64, error) {
	predictions := make(map[string]float64, len(m.TargetOrder))

	for _, target := range m.TargetOrder {
		tree, ok := m.Trees[target]
		if !ok {
			return nil, fmt.Errorf("tree structure not found for target: %s", target)
		}
		predictions[target] = traverseTree(tree, normalized)
	}

	if debug {
		log.Printf("🔍 DEBUG: Tree predictions: %+v", predictions)
	}

	return predictions, nil
}

// traverseTree рекурсивный обход до листового узла
func traverseTree(node *TreeNode, features map[string]float64) float64 {
	if node == nil {
		return 0.0
	}
	if node.Type == "leaf" {
		return node.Value
	}

	featureVal, ok := features[node.Feature]
	if !ok {
		featureVal = 0.0
	}

	// sklearn использует условие <= для левой ветви
	if featureVal <= node.Threshold {
		return traverseTree(node.Left, features)
	}
	return traverseTree(node.Right, features)
}

// abs вспомогательная функция для отладки
func abs(x float64) float64 {
	if x < 0 {
		return -x
	}
	return x
}

// ============================================================================
// 🔧 ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
// ============================================================================

// extractFeatures извлекает признаки из образца
// 🔧 ВАЖНО: имена ключей должны ТОЧНО совпадать с feature_order из обучения!
func extractFeatures(sample *models.ExportFullSample) (map[string]float64, error) {
	features := make(map[string]float64)

	var totalMass, bitumenMass, aggregateMass, fillerMass, modifierMass float64
	var bitumenDensity, aggregateDensity float64

	// 🔧 УДАЛЕНО: modifierActivityWeighted (нет справочных коэффициентов)

	// Агрегация по компонентам рецепта
	for _, comp := range sample.Recipe {
		totalMass += comp.MassKg

		switch comp.CategoryID {
		case 1: // aggregate
			aggregateMass += comp.MassKg
			if comp.Density != nil && *comp.Density > 0 {
				aggregateDensity = *comp.Density
			}
		case 2: // binder (bitumen)
			bitumenMass += comp.MassKg
			if comp.Density != nil && *comp.Density > 0 {
				bitumenDensity = *comp.Density
			}
		case 3: // filler
			fillerMass += comp.MassKg
		case 4: // modifier
			modifierMass += comp.MassKg
		}
	}

	// 🔧 Базовые массы
	features["total_mass"] = totalMass
	features["bitumen_mass"] = bitumenMass
	features["aggregate_mass"] = aggregateMass
	features["filler_mass"] = fillerMass
	features["modifier_mass"] = modifierMass

	// 🔧 Относительные доли (ЗАЩИТА от деления на ноль)
	if totalMass > 1e-10 {
		features["bitumen_ratio"] = bitumenMass / totalMass
		features["modifier_ratio"] = modifierMass / totalMass
	} else {
		features["bitumen_ratio"] = 0.0
		features["modifier_ratio"] = 0.0
	}

	// 🔧 УДАЛЕНО: modifier_activity (нет справочных коэффициентов)

	// 🔧 Плотности (если заданы)
	if bitumenDensity > 0 {
		features["bitumen_density"] = bitumenDensity
	}
	if aggregateDensity > 0 {
		features["aggregate_density"] = aggregateDensity
	}

	// 🔧 Гранулометрический состав (ситовой анализ)
	features["sieve_31500"] = sample.Granulometric.Sieve31500
	features["sieve_22400"] = sample.Granulometric.Sieve22400
	features["sieve_16000"] = sample.Granulometric.Sieve16000
	features["sieve_11200"] = sample.Granulometric.Sieve11200
	features["sieve_8000"] = sample.Granulometric.Sieve8000
	features["sieve_5600"] = sample.Granulometric.Sieve5600
	features["sieve_4000"] = sample.Granulometric.Sieve4000
	features["sieve_2000"] = sample.Granulometric.Sieve2000
	features["sieve_0125"] = sample.Granulometric.Sieve0125
	features["sieve_0063"] = sample.Granulometric.Sieve0063

	return features, nil
}

// enrichRecipe подставляет CategoryID и плотность из репозитория
func enrichRecipe(
	ctx context.Context,
	repo *repository.Repository,
	requestRecipe []models.RecipeRequest,
) ([]models.RecipeComposition, error) {
	result := make([]models.RecipeComposition, 0, len(requestRecipe))

	// Дефолтные плотности по категориям (fallback)
	defaultDensities := map[int64]float64{
		1: 2.65, // aggregate
		2: 1.02, // binder
		3: 2.80, // filler
		4: 2.20, // modifier
		5: 1.00, // water
	}

	for _, reqItem := range requestRecipe {
		ing, err := repo.GetIngredient(ctx, reqItem.IngredientID)
		if err != nil {
			return nil, fmt.Errorf("get ingredient %d: %w", reqItem.IngredientID, err)
		}

		// 🔧 Обновленная логика плотности:
		// Приоритет: 1) из запроса, 2) из БД (справочная, NOT NULL), 3) дефолт
		density := reqItem.Density
		if density == nil || *density <= 0 {
			if ing.Density > 0 {
				// ing.Density теперь float64 (не *float64)
				d := ing.Density
				density = &d
			} else {
				defaultVal := defaultDensities[ing.CategoryID]
				density = &defaultVal
			}
		}

		item := models.RecipeComposition{
			IngredientID: reqItem.IngredientID,
			CategoryID:   ing.CategoryID,
			Density:      density,
			MassKg:       reqItem.MassKg,
		}
		result = append(result, item)
	}

	return result, nil
}
