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

// TreeNode рекурсивная структура узла дерева решений
type TreeNode struct {
	Type      string    `json:"type"` // "split" | "leaf"
	Feature   string    `json:"feature,omitempty"`
	Threshold float64   `json:"threshold,omitempty"`
	Left      *TreeNode `json:"left,omitempty"`
	Right     *TreeNode `json:"right,omitempty"`
	Value     float64   `json:"value,omitempty"` // только для листов
}

// NormParam параметры нормализации
type NormParam struct {
	Mean   float64 `json:"mean"`
	Std    float64 `json:"std"`
	Method string  `json:"method,omitempty"`
}

// PredictionModel структура загруженной модели Decision Tree
type PredictionModel struct {
	ModelType    string                        `json:"model_type"`
	Trees        map[string]*TreeNode          `json:"trees"`
	FeatureOrder []string                      `json:"feature_order"`
	TargetOrder  []string                      `json:"target_order"`
	NormParams   map[string]NormParam          `json:"norm_params"`
	repo         *repository.Repository
}

// LoadPredictionModel загружает модель Decision Tree из JSON
func LoadPredictionModel(filepath string, repo *repository.Repository) (*PredictionModel, error) {
	data, err := os.ReadFile(filepath)
	if err != nil {
		return nil, fmt.Errorf("read model file: %w", err)
	}

	var model PredictionModel
	if err := json.Unmarshal(data, &model); err != nil {
		return nil, fmt.Errorf("parse model JSON: %w", err)
	}

	if len(model.NormParams) == 0 {
		return nil, fmt.Errorf("norm_params not loaded from JSON")
	}
	if len(model.FeatureOrder) == 0 || len(model.TargetOrder) == 0 {
		return nil, fmt.Errorf("feature_order or target_order missing")
	}
	if model.Trees == nil {
		return nil, fmt.Errorf("DecisionTree model requires trees structure")
	}

	for _, fname := range model.FeatureOrder {
		if _, ok := model.NormParams[fname]; !ok {
			log.Printf("Warning: feature '%s' in FeatureOrder but not in NormParams", fname)
		}
	}

	log.Printf("Loaded model: DecisionTree (targets: %v, features: %d)",
		model.TargetOrder, len(model.FeatureOrder))

	model.repo = repo
	return &model, nil
}

// Predict делает прогноз с использованием Decision Tree
func (m *PredictionModel) Predict(ctx context.Context, req models.PredictRequest, debug bool) (map[string]float64, error) {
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

	features, err := extractFeatures(sample)
	if err != nil {
		return nil, fmt.Errorf("extract features: %w", err)
	}

	// Нормализация признаков
	normalized := make(map[string]float64, len(m.FeatureOrder))
	for _, fname := range m.FeatureOrder {
		value, exists := features[fname]
		if !exists {
			return nil, fmt.Errorf("feature '%s' not found in extracted features", fname)
		}

		param, ok := m.NormParams[fname]
		if !ok {
			log.Printf("Warning: no norm param for feature '%s', using raw value", fname)
			normalized[fname] = value
			continue
		}

		if param.Std > 1e-10 {
			normalized[fname] = (value - param.Mean) / param.Std
		} else {
			normalized[fname] = value
		}
	}

	// Прогноз через обход дерева
	predictions := make(map[string]float64, len(m.TargetOrder))
	for _, target := range m.TargetOrder {
		tree, ok := m.Trees[target]
		if !ok {
			return nil, fmt.Errorf("tree structure not found for target: %s", target)
		}
		predictions[target] = traverseTree(tree, normalized)
	}

	// Sanity check: проверка на физическую осмысленность
	physicalBounds := map[string][2]float64{
		"max_density":      {2.1, 2.9},
		"bulk_density":     {2.0, 2.9},
		"water_resistance": {0.5, 1.0},
		"rut_depth_mm":     {0.0, 15.0},
	}

	for target, pred := range predictions {
		if bounds, ok := physicalBounds[target]; ok {
			if pred < bounds[0] || pred > bounds[1] {
				log.Printf("Warning: Prediction for %s = %.4f is outside physical bounds [%.2f, %.2f]",
					target, pred, bounds[0], bounds[1])
			}
		}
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

	if featureVal <= node.Threshold {
		return traverseTree(node.Left, features)
	}
	return traverseTree(node.Right, features)
}

func extractFeatures(sample *models.ExportFullSample) (map[string]float64, error) {
	features := make(map[string]float64)

	var bitumenContent, aggregateContent, fillerContent, modifierContent float64
	var bitumenDensity, aggregateDensity float64

	for _, comp := range sample.Recipe {
		switch comp.CategoryID {
		case 1: // aggregate
			aggregateContent += comp.ContentPct
			if comp.Density != nil && *comp.Density > 0 {
				aggregateDensity = *comp.Density
			}
		case 2: // binder
			bitumenContent += comp.ContentPct
			if comp.Density != nil && *comp.Density > 0 {
				bitumenDensity = *comp.Density
			}
		case 3: // filler
			fillerContent += comp.ContentPct
		case 4: // modifier
			modifierContent += comp.ContentPct
		}
	}

	features["bitumen_content"] = bitumenContent
	features["aggregate_content"] = aggregateContent
	features["filler_content"] = fillerContent
	features["modifier_content"] = modifierContent

	mineralContent := aggregateContent + fillerContent

	if mineralContent > 1e-10 {
		features["bitumen_ratio"] = bitumenContent / (mineralContent + bitumenContent)
		features["modifier_ratio"] = modifierContent / (mineralContent + modifierContent + bitumenContent)
	} else {
		features["bitumen_ratio"] = 0.0
		features["modifier_ratio"] = 0.0
	}

	if bitumenDensity > 0 {
		features["bitumen_density"] = bitumenDensity
	}
	if aggregateDensity > 0 {
		features["aggregate_density"] = aggregateDensity
	}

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
		if density == nil || *density <= 0 {
			if ing.Density != nil && *ing.Density > 0 {
				density = ing.Density
			} else {
				defaultVal := defaultDensities[ing.CategoryID]
				density = &defaultVal
			}
		}

		item := models.RecipeComposition{
			IngredientID: reqItem.IngredientID,
			CategoryID:   ing.CategoryID,
			Density:      density,
			ContentPct:   reqItem.Content,
		}
		result = append(result, item)
	}

	return result, nil
}
