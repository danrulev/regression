package service

import (
	"context"
	"database/sql"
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
	ModelType          ModelType                     `json:"model_type"`
	Intercept          map[string]float64            `json:"intercept,omitempty"`
	Coefficients       map[string]map[string]float64 `json:"coefficients,omitempty"`
	Trees              map[string]*TreeNode          `json:"trees,omitempty"`
	FeatureImportances map[string]map[string]float64 `json:"feature_importances,omitempty"`
	FeatureOrder       []string                      `json:"feature_order"`
	TargetOrder        []string                      `json:"target_order"`
	NormParams         map[string]NormParam          `json:"norm_params"`
	repo               *repository.Repository
	// 🔧 Кэш категорий для надёжной работы
	categoryCache map[int64]string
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
			log.Printf("⚠️ Warning: feature '%s' in FeatureOrder but not in NormParams", fname)
		}
	}

	model.repo = repo
	model.categoryCache = make(map[int64]string)

	if repo != nil {
		cats, err := repo.GetAllCategories(context.Background())
		if err != nil {
			log.Printf("⚠️ Warning: failed to load categories: %v", err)
		} else if len(cats) == 0 {
			log.Printf("⚠️ Warning: no categories found in DB")
		} else {
			for _, c := range cats {
				model.categoryCache[c.ID] = c.Name
				log.Printf("📦 Loaded category: %d → %s", c.ID, c.Name) // ← DEBUG
			}
		}
	}

	return &model, nil
}

// Predict — основной метод прогноза
func (m *PredictionModel) Predict(ctx context.Context, req models.PredictRequest, debug bool) (map[string]float64, error) {
	// 1. Обогащение рецепта
	ingredientCache := make(map[int64]*models.Ingredient)
	enrichedRecipe, err := enrichRecipe(ctx, m.repo, req.Recipe, ingredientCache)
	if err != nil {
		return nil, fmt.Errorf("enrich recipe: %w", err)
	}

	// 2. Конвертация GranulometricData → Granulometric
	granulometric := convertGranulometricData(req.Granulometric)

	// 3. Создание временного образца
	sample := &models.ExportFullSample{
		Sample: models.Sample{
			ID:          -1,
			Name:        "prediction_request",
			MixtureType: "A",
		},
		Recipe:        enrichedRecipe,
		Granulometric: granulometric,
	}

	// 4. Параметры замешивания
	if req.MixingParams != nil {
		var pavPercent sql.NullFloat64
		if req.MixingParams.PAVPercentInBitumen != nil {
			pavPercent = sql.NullFloat64{Float64: *req.MixingParams.PAVPercentInBitumen, Valid: true}
		}
		sample.MixingParams = &models.MixingParameters{
			TotalMixMassKg:      req.MixingParams.TotalMixMassKg,
			BitumenMassKg:       req.MixingParams.BitumenMassKg,
			PAVPresent:          req.MixingParams.PAVPresent,
			PAVPercentInBitumen: pavPercent,
		}
	}

	// 5. Извлечение признаков
	// 🔧 Передаём categoryCache для корректной категоризации
	ingredientCategoryCache := make(map[int64]string)
	for ingID, ing := range ingredientCache {
		if catName, ok := m.categoryCache[ing.CategoryID]; ok {
			ingredientCategoryCache[ingID] = catName
		}
	}

	features, err := extractFeatures(sample, ingredientCache, m.categoryCache)
	if err != nil {
		return nil, fmt.Errorf("extract features: %w", err)
	}

	for _, fname := range m.FeatureOrder {
		if _, exists := features[fname]; !exists {
			features[fname] = 0.0
		}
	}

	if debug {
		log.Printf("🔍 DEBUG: Raw features:")
		for _, fname := range m.FeatureOrder {
			val := features[fname] // теперь всегда существует
			log.Printf("   %s: %.4f", fname, val)
		}
	}

	// 6. Нормализация
	normalized := make(map[string]float64, len(m.FeatureOrder))
	for _, fname := range m.FeatureOrder {
		value, exists := features[fname]
		if !exists {
			return nil, fmt.Errorf("feature '%s' not found in extracted features", fname)
		}
		param, ok := m.NormParams[fname]
		if !ok {
			log.Printf("⚠️ Warning: no norm param for '%s', using raw value", fname)
			normalized[fname] = value
			continue
		}
		if param.Std > 1e-10 {
			normalized[fname] = (value - param.Mean) / param.Std
		} else {
			normalized[fname] = value
		}
	}

	// 7. Прогноз по типу модели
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

	// 8. Sanity check: физически осмысленные границы
	physicalBounds := map[string][2]float64{
		"bulk_density":                      {2.0, 2.8},
		"max_density":                       {2.2, 3.0},
		"air_voids":                         {2.0, 10.0},
		"voids_in_mineral_aggregate":        {10.0, 20.0},
		"voids_filled_with_bitumen_binders": {50.0, 85.0},
		"average_track_depth":               {0.0, 10.0},
		"water_resistance":                  {0.5, 1.2},
		"marshall_destructive_load":         {3000, 15000},
		"marshall_deformation":              {1.0, 6.0},
	}

	for target, pred := range predictions {
		if bounds, ok := physicalBounds[target]; ok {
			if pred < bounds[0] || pred > bounds[1] {
				log.Printf("⚠️ WARNING: Prediction for %s = %.4f outside bounds [%.2f, %.2f]",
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
			value += coef * fval
		}
		predictions[target] = value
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

// ============================================================================
// 🔧 ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ — ИСПРАВЛЕННЫЕ
// ============================================================================

func convertGranulometricData(data models.GranulometricData) models.Granulometric {
	return models.Granulometric{
		ID:        0,
		SampleID:  0,
		Sieve45:   data.Sieve45,
		Sieve315:  data.Sieve315,
		Sieve224:  data.Sieve224,
		Sieve16:   data.Sieve16,
		Sieve112:  data.Sieve112,
		Sieve8:    data.Sieve8,
		Sieve56:   data.Sieve56,
		Sieve4:    data.Sieve4,
		Sieve2:    data.Sieve2,
		Sieve1:    data.Sieve1,
		Sieve063:  data.Sieve063,
		Sieve0063: data.Sieve0063,
	}
}

// extractFeatures — извлекает признаки из образца
// 🔧 ИСПРАВЛЕНО: правильное использование categoryCache + гарантированное наличие всех признаков
func extractFeatures(
	sample *models.ExportFullSample,
	ingredientCache map[int64]*models.Ingredient,
	categoryCache map[int64]string, // ← передаём напрямую, не создаём промежуточный мап
) (map[string]float64, error) {
	features := make(map[string]float64)

	var totalMass, bitumenMass, aggregateMass, fillerMass, modifierMass float64
	var aggDensitySum, aggMassSum, bitDensitySum, bitMassSum float64

	for _, comp := range sample.Recipe {
		totalMass += comp.MassKgPerTon

		ing, ok := ingredientCache[comp.IngredientID]
		if !ok {
			log.Printf("⚠️ Warning: ingredient %d not in cache", comp.IngredientID)
			continue
		}

		// 🔧 Получаем плотность
		density := getEffectiveDensity(comp)

		// 🔧 ИСПРАВЛЕНО: ищем категорию по category_id в categoryCache
		catName, known := categoryCache[ing.CategoryID]

		if known {
			switch catName {
			case "aggregate":
				aggregateMass += comp.MassKgPerTon
				if density > 0 {
					aggDensitySum += density * comp.MassKgPerTon
					aggMassSum += comp.MassKgPerTon
				}
			case "binder":
				bitumenMass += comp.MassKgPerTon
				if density > 0 {
					bitDensitySum += density * comp.MassKgPerTon
					bitMassSum += comp.MassKgPerTon
				}
			case "filler":
				fillerMass += comp.MassKgPerTon
			case "modifier":
				modifierMass += comp.MassKgPerTon
			}
		} else {
			log.Printf("⚠️ Warning: unknown category_id %d for ingredient %d (name: %s)",
				ing.CategoryID, ing.ID, ing.Name)
		}
	}

	// Базовые массы
	features["total_mass"] = totalMass
	features["bitumen_mass"] = bitumenMass
	features["aggregate_mass"] = aggregateMass
	features["filler_mass"] = fillerMass
	features["modifier_mass"] = modifierMass

	// Относительные доли
	if totalMass > 1e-10 {
		features["bitumen_ratio"] = bitumenMass / totalMass
		features["modifier_ratio"] = modifierMass / totalMass
		features["filler_ratio"] = fillerMass / totalMass
		features["aggregate_ratio"] = aggregateMass / totalMass
	}

	// 🔧 КРИТИЧНО: ВСЕГДА добавляем признаки плотностей, даже если 0
	// Модель обучалась с этими признаками — они ДОЛЖНЫ присутствовать при прогнозе
	// Если масс нет — ставим 0, иначе считаем средневзвешенное
	aggDensity := 0.0
	if aggMassSum > 1e-10 {
		aggDensity = aggDensitySum / aggMassSum
	}
	bitDensity := 0.0
	if bitMassSum > 1e-10 {
		bitDensity = bitDensitySum / bitMassSum
	}

	features["aggregate_density"] = aggDensity
	features["bitumen_density"] = bitDensity

	// Гранулометрия — 12 сит
	features["sieve_45"] = sample.Granulometric.Sieve45
	features["sieve_315"] = sample.Granulometric.Sieve315
	features["sieve_224"] = sample.Granulometric.Sieve224
	features["sieve_16"] = sample.Granulometric.Sieve16
	features["sieve_112"] = sample.Granulometric.Sieve112
	features["sieve_8"] = sample.Granulometric.Sieve8
	features["sieve_56"] = sample.Granulometric.Sieve56
	features["sieve_4"] = sample.Granulometric.Sieve4
	features["sieve_2"] = sample.Granulometric.Sieve2
	features["sieve_1"] = sample.Granulometric.Sieve1
	features["sieve_063"] = sample.Granulometric.Sieve063
	features["sieve_0063"] = sample.Granulometric.Sieve0063

	// Параметры замешивания
	if sample.MixingParams != nil {
		features["mix_total_mass"] = sample.MixingParams.TotalMixMassKg
		features["mix_bitumen_mass"] = sample.MixingParams.BitumenMassKg
		features["mix_pav_present"] = boolToFloat(sample.MixingParams.PAVPresent)
		if sample.MixingParams.PAVPercentInBitumen.Valid {
			features["mix_pav_percent"] = sample.MixingParams.PAVPercentInBitumen.Float64
		}
	}

	// Содержание фракций
	for _, frac := range sample.FractionContent {
		key := fmt.Sprintf("fraction_%d", frac.IngredientID)
		features[key] = frac.FractionPercent
	}

	// Тип смеси (one-hot) — ВСЕГДА добавляем все 5, даже если 0
	// Модель ожидает все one-hot признаки
	features["mixture_A"] = 0.0
	features["mixture_B"] = 0.0
	features["mixture_C"] = 0.0
	features["mixture_D"] = 0.0
	features["mixture_E"] = 0.0

	switch sample.Sample.MixtureType {
	case "A":
		features["mixture_A"] = 1.0
	case "B":
		features["mixture_B"] = 1.0
	case "C":
		features["mixture_C"] = 1.0
	case "D":
		features["mixture_D"] = 1.0
	case "E":
		features["mixture_E"] = 1.0
	}

	return features, nil
}

// getEffectiveDensity возвращает приоритетную плотность из RecipeComposition
// 🔧 AverageDensity имеет приоритет, TrueDensity — резерв
func getEffectiveDensity(comp models.RecipeComposition) float64 {
	if comp.AverageDensity != nil && *comp.AverageDensity > 0 {
		return *comp.AverageDensity
	}
	if comp.TrueDensity != nil && *comp.TrueDensity > 0 {
		return *comp.TrueDensity
	}
	return 0
}

// enrichRecipe — обогащает рецепт данными ингредиентов
func enrichRecipe(
	ctx context.Context,
	repo *repository.Repository,
	requestRecipe []models.RecipeRequest,
	ingredientCache map[int64]*models.Ingredient,
) ([]models.RecipeComposition, error) {
	result := make([]models.RecipeComposition, 0, len(requestRecipe))

	for _, reqItem := range requestRecipe {
		_, err := getIngredient(ctx, repo, reqItem.IngredientID, ingredientCache)
		if err != nil {
			return nil, fmt.Errorf("get ingredient %d: %w", reqItem.IngredientID, err)
		}

		comp := models.RecipeComposition{
			ID:             0,
			SampleID:       0,
			IngredientID:   reqItem.IngredientID,
			MassKgPerTon:   reqItem.MassKgPerTon,
			MassKgPerBatch: sql.NullFloat64{},
			// 🔧 Плотности берём ТОЛЬКО из запроса — в Ingredient их нет!
			AverageDensity: reqItem.AverageDensity,
			TrueDensity:    reqItem.TrueDensity,
		}

		result = append(result, comp)
	}

	return result, nil
}

// getIngredient — получение ингредиента с кэшированием
func getIngredient(
	ctx context.Context,
	repo *repository.Repository,
	ingredientID int64,
	cache map[int64]*models.Ingredient,
) (*models.Ingredient, error) {
	if ing, ok := cache[ingredientID]; ok {
		return ing, nil
	}

	if repo == nil {
		// Fallback для тестов
		ing := &models.Ingredient{
			ID:         ingredientID,
			Name:       fmt.Sprintf("ingredient_%d", ingredientID),
			CategoryID: 1,
		}
		cache[ingredientID] = ing
		return ing, nil
	}

	ing, err := repo.GetIngredient(ctx, ingredientID)
	if err != nil {
		return nil, err
	}

	cache[ingredientID] = ing
	return ing, nil
}

func boolToFloat(b bool) float64 {
	if b {
		return 1.0
	}
	return 0.0
}
