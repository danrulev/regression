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

	//  Автоопределение типа модели по наличию полей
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
			log.Printf("️  Warning: feature '%s' in FeatureOrder but not in NormParams", fname)
		}
	}

	log.Printf("🔍 Loaded model: %s (targets: %v, features: %d)",
		model.ModelType, model.TargetOrder, len(model.FeatureOrder))
	log.Printf(" Norm params: %d entries", len(model.NormParams))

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
	physicalBounds := map[string][2]float64{
		"max_density":      {2.1, 2.9},  // г/см³
		"bulk_density":     {2.0, 2.9},  // г/см³
		"water_resistance": {0.5, 1.0},  // коэф.
		"rut_depth_mm":     {0.0, 15.0}, // мм (немного расширил верхнюю границу для надежности)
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

// predictLinear прогноз через линейную формулу: y = b₀ + Σ(w·xⱼ)
func (m *PredictionModel) predictLinear(normalized map[string]float64, debug bool) (map[string]float64, error) {
	predictions := make(map[string]float64, len(m.TargetOrder))

	for _, target := range m.TargetOrder {
		intercept, ok := m.Intercept[target]
		if !ok {
			return nil, fmt.Errorf("intercept not found for target: %s", target)
		}
		value := intercept

		// 🔧 КРИТИЧНО: идём СТРОГО по FeatureOrder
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

// internal/service/prediction.go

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

	// Базовые признаки (суммы долей)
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

	// ❌ УДАЛЕНО: totalContent

	// Плотности
	if bitumenDensity > 0 {
		features["bitumen_density"] = bitumenDensity
	}
	if aggregateDensity > 0 {
		features["aggregate_density"] = aggregateDensity
	}

	// Гранулометрический состав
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

		// Приоритет: 1) из запроса, 2) из БД, 3) дефолт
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

// internal/service/prediction.go

// PredictionModelSet набор моделей (по одной на таргет)
type PredictionModelSet struct {
	Models map[string]*SingleTargetModel `json:"models"`
	repo   *repository.Repository
}

// LoadPredictionModelSet загружает каскадные модели
// LoadPredictionModelSet загружает все модели из директории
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

// Predict делает каскадный прогноз
func (s *PredictionModelSet) Predict(ctx context.Context, req models.PredictRequest, debug bool) (map[string]float64, error) {
	// Обогащение рецептуры
	enrichedRecipe, err := enrichRecipe(ctx, s.repo, req.Recipe)
	if err != nil {
		return nil, fmt.Errorf("enrich recipe: %w", err)
	}

	sample := &models.ExportFullSample{
		Sample:        models.Sample{ID: -1, Name: "prediction_request"},
		Recipe:        enrichedRecipe,
		Granulometric: req.Granulometric,
	}

	// Извлекаем все признаки
	allFeatures, err := extractFeatures(sample)
	if err != nil {
		return nil, fmt.Errorf("extract features: %w", err)
	}

	predictions := make(map[string]float64)

	// Предсказываем 4 таргета
	for target, model := range s.Models {
		pred, err := s.predictSingleModel(model, allFeatures, debug)
		if err != nil {
			log.Printf("⚠️  Failed to predict %s: %v", target, err)
			continue
		}
		predictions[target] = pred
	}

	// Рассчитываем дополнительные свойства по формулам
	if maxDensity, ok := predictions["max_density"]; ok && maxDensity > 0 {
		if bulkDensity, ok := predictions["bulk_density"]; ok && bulkDensity > 0 {
			// air_voids_pct = (1 - bulk/max) × 100
			airVoids := (1.0 - bulkDensity/maxDensity) * 100.0
			predictions["air_voids_pct"] = airVoids

			// VMA = 100 - (bulk × aggregate_content / aggregate_density)
			aggregateContent := allFeatures["aggregate_content"]
			aggregateDensity := allFeatures["aggregate_density"]
			if aggregateDensity > 0 {
				vma := 100.0 - (bulkDensity * aggregateContent / aggregateDensity)
				predictions["voids_in_mineral_aggregate_pct"] = vma

				// VFA = (VMA - air_voids) / VMA × 100
				if vma > 0 {
					vfa := (vma - airVoids) / vma * 100.0
					predictions["bitumen_filled_voids_pct"] = vfa
				}
			}
		}
	}

	return predictions, nil
}

// predictSingleModel делает прогноз для одной модели с поддержкой полиномиальных признаков
func (s *PredictionModelSet) predictSingleModel(
	model *SingleTargetModel,
	features map[string]float64,
	debug bool,
) (float64, error) {

	// 1. Нормализуем БАЗОВЫЕ признаки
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

	// 2. Создаем пространство полиномиальных признаков (взаимодействия 2-й степени)
	// Это эмулирует PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)
	polyFeatures := make(map[string]float64)

	// Сначала копируем нормализованные базовые признаки
	for fname, val := range normalized {
		polyFeatures[fname] = val
	}

	// Добавляем попарные произведения (взаимодействия)
	baseCount := len(model.BaseFeatures)
	for i := 0; i < baseCount; i++ {
		for j := i + 1; j < baseCount; j++ {
			fname1 := model.BaseFeatures[i]
			fname2 := model.BaseFeatures[j]
			// Имя признака должно точно совпадать с тем, что генерирует sklearn: "fname1 fname2"
			polyName := fname1 + " " + fname2
			polyFeatures[polyName] = normalized[fname1] * normalized[fname2]
		}
	}

	// 3. Линейная модель: y = intercept + Σ(coef * x)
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
