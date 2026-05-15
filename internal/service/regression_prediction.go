package service

import (
	"context"
	"encoding/json"
	"fmt"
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
		if model.Coefficients != nil && len(model.Coefficients) > 0 {
			model.ModelType = ModelTypeRidge
		} else if model.Trees != nil && len(model.Trees) > 0 {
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

	fmt.Printf("🔍 Loaded model: %s (targets: %v)\n", model.ModelType, model.TargetOrder)
	fmt.Printf("🔍 Norm params: %d entries\n", len(model.NormParams))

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
		fmt.Printf("🔍 DEBUG: Raw features:\n")
		for _, fname := range m.FeatureOrder {
			fmt.Printf("   %s: %.4f\n", fname, features[fname])
		}
	}

	// 2. Нормализация (ОБЯЗАТЕЛЬНО — пороги дерева обучены на X_norm!)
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

	if debug {
		fmt.Printf("🔍 DEBUG: Normalized features:\n")
		for _, fname := range m.FeatureOrder {
			fmt.Printf("   %s: %.4f\n", fname, normalized[fname])
		}
	}

	// 3. Прогноз — выбор алгоритма по типу модели
	switch m.ModelType {
	case ModelTypeRidge:
		return m.predictLinear(normalized, debug)
	case ModelTypeDecisionTree:
		return m.predictTree(normalized, debug)
	default:
		return nil, fmt.Errorf("unknown model type: %s", m.ModelType)
	}
}

// predictLinear прогноз через линейную формулу: y = b₀ + Σ(wⱼ·xⱼ)
func (m *PredictionModel) predictLinear(normalized map[string]float64, debug bool) (map[string]float64, error) {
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

	if debug {
		fmt.Printf("🔍 DEBUG: Linear prediction for %s = %.4f\n",
			m.TargetOrder[0], predictions[m.TargetOrder[0]])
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
		fmt.Printf("🔍 DEBUG: Tree predictions: %+v\n", predictions)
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
		// В production: log.Warnf("missing feature %s", node.Feature)
		featureVal = 0.0
	}

	// sklearn использует условие <= для левой ветви
	if featureVal <= node.Threshold {
		return traverseTree(node.Left, features)
	}
	return traverseTree(node.Right, features)
}

// ============================================================================
// 🔧 ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ (без изменений)
// ============================================================================

// extractFeatures извлекает признаки из образца
func extractFeatures(sample *models.ExportFullSample) (map[string]float64, error) {
	features := make(map[string]float64)

	var totalMass, bitumenMass, aggregateMass, fillerMass, modifierMass float64
	var bitumenDensity, aggregateDensity float64
	modifierActivityWeighted := 0.0

	coefMap := make(map[int64]float64)
	for _, coef := range sample.Coefficients {
		coefMap[coef.IngredientID] = coef.ActivityCoef
	}

	for _, comp := range sample.Recipe {
		totalMass += comp.MassKg

		switch comp.CategoryID {
		case 1: // aggregate
			aggregateMass += comp.MassKg
			if comp.Density != nil {
				aggregateDensity = *comp.Density
			}
		case 2: // binder
			bitumenMass += comp.MassKg
			if comp.Density != nil {
				bitumenDensity = *comp.Density
			}
		case 3: // filler
			fillerMass += comp.MassKg
		case 4: // modifier
			modifierMass += comp.MassKg
			if actCoef, ok := coefMap[comp.IngredientID]; ok {
				modifierActivityWeighted += comp.MassKg * actCoef
			}
		}
	}

	features["total_mass"] = totalMass
	features["bitumen_mass"] = bitumenMass
	features["aggregate_mass"] = aggregateMass
	features["filler_mass"] = fillerMass
	features["modifier_mass"] = modifierMass

	if totalMass > 0 {
		features["bitumen_ratio"] = bitumenMass / totalMass
		features["modifier_ratio"] = modifierMass / totalMass
	}

	if modifierMass > 0 {
		features["modifier_activity"] = modifierActivityWeighted / modifierMass
	} else {
		features["modifier_activity"] = 0
	}

	if bitumenDensity > 0 {
		features["bitumen_density"] = bitumenDensity
	}
	if aggregateDensity > 0 {
		features["aggregate_density"] = aggregateDensity
	}

	features["sieve_0071"] = sample.Granulometric.Sieve0071
	features["sieve_0315"] = sample.Granulometric.Sieve0315
	features["sieve_0630"] = sample.Granulometric.Sieve0630
	features["sieve_2500"] = sample.Granulometric.Sieve2500
	features["sieve_5000"] = sample.Granulometric.Sieve5000
	features["sieve_10000"] = sample.Granulometric.Sieve10000

	return features, nil
}

// enrichRecipe подставляет CategoryID и плотность (без изменений)
func enrichRecipe(
	ctx context.Context,
	repo *repository.Repository,
	requestRecipe []models.RecipeRequest,
) ([]models.RecipeComposition, error) {
	result := make([]models.RecipeComposition, 0, len(requestRecipe))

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

		density := reqItem.Density
		if density == nil {
			ingredient, err := repo.GetIngredient(ctx, reqItem.IngredientID)
			if err != nil {
				defaultVal := defaultDensities[ing.CategoryID]
				density = &defaultVal
			} else {
				density = ingredient.Density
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
