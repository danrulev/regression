package service

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"regression/internal/models"
	"regression/internal/repository"
	"strings"
)

type ModelType string

const (
	ModelTypeRidge        ModelType = "Ridge"
	ModelTypeDecisionTree ModelType = "DecisionTreeRegressor"
)

type TreeNode struct {
	Type      string    `json:"type"`
	Feature   string    `json:"feature,omitempty"`
	Threshold float64   `json:"threshold,omitempty"`
	Left      *TreeNode `json:"left,omitempty"`
	Right     *TreeNode `json:"right,omitempty"`
	Value     float64   `json:"value,omitempty"`
}

type NormParam struct {
	Mean   float64 `json:"mean"`
	Std    float64 `json:"std"`
	Method string  `json:"method,omitempty"`
}

type PredictionModel struct {
	ModelType ModelType `json:"model_type"`

	Intercept    map[string]float64            `json:"intercept,omitempty"`
	Coefficients map[string]map[string]float64 `json:"coefficients,omitempty"`

	Trees              map[string]*TreeNode          `json:"trees,omitempty"`
	FeatureImportances map[string]map[string]float64 `json:"feature_importances,omitempty"`

	FeatureOrder []string             `json:"feature_order"`
	TargetOrder  []string             `json:"target_order"`
	NormParams   map[string]NormParam `json:"norm_params"`

	repo *repository.Repository
}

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

	if model.ModelType == "" {
		if len(model.Coefficients) > 0 {
			model.ModelType = ModelTypeRidge
		} else if len(model.Trees) > 0 {
			model.ModelType = ModelTypeDecisionTree
		} else {
			return nil, fmt.Errorf("cannot detect model type: missing coefficients and trees")
		}
	}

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

	for _, fname := range model.FeatureOrder {
		if _, ok := model.NormParams[fname]; !ok {
			log.Printf("️  Warning: feature '%s' in FeatureOrder but not in NormParams", fname)
		}
	}

	log.Printf("🔍 Loaded model: %s (targets: %v, features: %d)",
		model.ModelType, model.TargetOrder, len(model.FeatureOrder))
	log.Printf(" Norm params: %d entries", len(model.NormParams))

	model.repo = repo
	return &model, nil
}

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

	normalized := make(map[string]float64, len(m.FeatureOrder))
	for _, fname := range m.FeatureOrder {
		value, exists := features[fname]
		if !exists {
			return nil, fmt.Errorf("feature '%s' not found in extracted features", fname)
		}

		param, ok := m.NormParams[fname]
		if !ok {
			log.Printf("⚠️  Warning: no norm param for feature '%s', using raw value", fname)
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
		log.Printf("🔍 DEBUG: Normalized features:")
		for _, fname := range m.FeatureOrder {
			log.Printf("   %s: %.4f", fname, normalized[fname])
		}
	}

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

	physicalBounds := map[string][2]float64{
		"max_density":      {2.1, 2.9},
		"bulk_density":     {2.0, 2.9},
		"water_resistance": {0.5, 1.0},
		"rut_depth_mm":     {0.0, 15.0},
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

func (m *PredictionModel) predictLinear(normalized map[string]float64, debug bool) (map[string]float64, error) {
	predictions := make(map[string]float64, len(m.TargetOrder))

	for _, target := range m.TargetOrder {
		intercept, ok := m.Intercept[target]
		if !ok {
			return nil, fmt.Errorf("intercept not found for target: %s", target)
		}
		value := intercept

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

func abs(x float64) float64 {
	if x < 0 {
		return -x
	}
	return x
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

	// Плотности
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

type SingleTargetModel struct {
	Target       string               `json:"target"`
	ModelType    string               `json:"model_type"`
	BaseFeatures []string             `json:"base_features"` // <-- ДОБАВИТЬ ЭТО ПОЛЕ
	NormParams   map[string]NormParam `json:"norm_params"`
	Intercept    float64              `json:"intercept"`
	Coefficients map[string]float64   `json:"coefficients"` // Ключи здесь будут вида "sieve_0063 bitumen_content"
	R2Score      float64              `json:"r2_score"`
}

type PredictionModelSet struct {
	Models map[string]*SingleTargetModel `json:"models"`
	repo   *repository.Repository
}

func LoadPredictionModelSet(modelsDir string, repo *repository.Repository) (*PredictionModelSet, error) {
	entries, err := os.ReadDir(modelsDir)
	if err != nil {
		return nil, fmt.Errorf("read models dir: %w", err)
	}

	set := &PredictionModelSet{
		Models: make(map[string]*SingleTargetModel),
		repo:   repo,
	}

	for _, entry := range entries {
		if entry.IsDir() || !strings.HasSuffix(entry.Name(), ".json") {
			continue
		}

		filepath := filepath.Join(modelsDir, entry.Name())
		data, err := os.ReadFile(filepath)
		if err != nil {
			log.Printf("⚠️  Failed to read %s: %v", filepath, err)
			continue
		}

		var model SingleTargetModel
		if err := json.Unmarshal(data, &model); err != nil {
			log.Printf("⚠️  Failed to parse %s: %v", filepath, err)
			continue
		}

		set.Models[model.Target] = &model
		log.Printf("✅ Loaded model for %s: %s (R²=%.4f,)",
			model.Target, model.ModelType, model.R2Score)
	}

	if len(set.Models) == 0 {
		return nil, fmt.Errorf("no models loaded from %s", modelsDir)
	}

	return set, nil
}

func (s *PredictionModelSet) Predict(ctx context.Context, req models.PredictRequest, debug bool) (map[string]float64, error) {
	enrichedRecipe, err := enrichRecipe(ctx, s.repo, req.Recipe)
	if err != nil {
		return nil, fmt.Errorf("enrich recipe: %w", err)
	}

	sample := &models.ExportFullSample{
		Sample:        models.Sample{ID: -1, Name: "prediction_request"},
		Recipe:        enrichedRecipe,
		Granulometric: req.Granulometric,
	}

	allFeatures, err := extractFeatures(sample)
	if err != nil {
		return nil, fmt.Errorf("extract features: %w", err)
	}

	predictions := make(map[string]float64)

	for target, model := range s.Models {
		pred, err := s.predictSingleModel(model, allFeatures, debug)
		if err != nil {
			log.Printf("⚠️  Failed to predict %s: %v", target, err)
			continue
		}
		predictions[target] = pred
	}

	if maxDensity, ok := predictions["max_density"]; ok && maxDensity > 0 {
		if bulkDensity, ok := predictions["bulk_density"]; ok && bulkDensity > 0 {
			airVoids := (1.0 - bulkDensity/maxDensity) * 100.0
			predictions["air_voids_pct"] = airVoids

			aggregateContent := allFeatures["aggregate_content"]
			aggregateDensity := allFeatures["aggregate_density"]
			if aggregateDensity > 0 {
				vma := 100.0 - (bulkDensity * aggregateContent / aggregateDensity)
				predictions["voids_in_mineral_aggregate_pct"] = vma

				if vma > 0 {
					vfa := (vma - airVoids) / vma * 100.0
					predictions["bitumen_filled_voids_pct"] = vfa
				}
			}
		}
	}

	return predictions, nil
}

func (s *PredictionModelSet) predictSingleModel(
	model *SingleTargetModel,
	features map[string]float64,
	debug bool,
) (float64, error) {
	normalized := make(map[string]float64, len(model.BaseFeatures))
	for _, fname := range model.BaseFeatures {
		value, exists := features[fname]
		if !exists {
			value = 0.0
		}

		if param, ok := model.NormParams[fname]; ok && param.Std > 1e-10 {
			normalized[fname] = (value - param.Mean) / param.Std
		} else {
			normalized[fname] = value
		}
	}

	polyFeatures := make(map[string]float64)

	for fname, val := range normalized {
		polyFeatures[fname] = val
	}

	baseCount := len(model.BaseFeatures)
	for i := 0; i < baseCount; i++ {
		for j := i + 1; j < baseCount; j++ {
			fname1 := model.BaseFeatures[i]
			fname2 := model.BaseFeatures[j]
			polyName := fname1 + " " + fname2
			polyFeatures[polyName] = normalized[fname1] * normalized[fname2]
		}
	}

	pred := model.Intercept
	for fname, coef := range model.Coefficients {
		if val, exists := polyFeatures[fname]; exists {
			pred += coef * val
		}
	}

	if debug {
		log.Printf("🔍 [%s] prediction = %.4f", model.Target, pred)
	}

	return pred, nil
}
