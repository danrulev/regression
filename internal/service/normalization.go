package service

import (
	"context"
	"encoding/csv"
	"encoding/json"
	"fmt"
	"log"
	"math"
	"os"
	"regression/internal/models"
	"regression/internal/repository"
	"sort"
	"strings"
)

// NormParams параметры нормализации одного признака
type NormParams struct {
	FeatureName string  `json:"feature_name"`
	Mean        float64 `json:"mean"`
	Std         float64 `json:"std"`
	Method      string  `json:"method"` // "zscore" | "none"
}

// NormalizationResult результат подготовки данных
type NormalizationResult struct {
	Samples       []NormalizedSample    `json:"samples"`
	FeatureParams map[string]NormParams `json:"feature_params"`
	TargetParams  map[string]NormParams `json:"target_params"`
	FeatureOrder  []string              `json:"feature_order"`
	TargetOrder   []string              `json:"target_order"`
}

// NormalizedSample один нормализованный образец
type NormalizedSample struct {
	SampleID int64              `json:"sample_id"`
	Features map[string]float64 `json:"features"`
	Targets  map[string]float64 `json:"targets"`
}

// NormalizationService сервис нормализации данных
type NormalizationService struct {
	repo            *repository.Repository
	categoryCache   map[int64]string // 🔧 Кэш категорий
	targetNameCache map[int64]string // 🔧 Кэш имён target_properties
}

func NewNormalizationService(repo *repository.Repository) *NormalizationService {
	s := &NormalizationService{repo: repo}
	s.initCaches(context.Background())
	return s
}

// initCaches загружает справочники в память
func (s *NormalizationService) initCaches(ctx context.Context) {
	s.categoryCache = make(map[int64]string)
	s.targetNameCache = make(map[int64]string)

	if s.repo == nil {
		return
	}

	// Категории
	cats, err := s.repo.GetAllCategories(ctx)
	if err == nil {
		for _, c := range cats {
			s.categoryCache[c.ID] = c.Name
		}
	}

	// Target properties
	props, err := s.repo.GetAllTargetProperties(ctx)
	if err == nil {
		for _, p := range props {
			s.targetNameCache[p.ID] = p.Name // 🔧 Используем name из БД!
		}
	}
}

// PrepareForPython основная публичная функция
func (s *NormalizationService) PrepareForPython(
	ctx context.Context,
	outputCSVPath string,
	outputParamsPath string,
) (*NormalizationResult, error) {
	filter := &models.SampleFilter{}

	samples, err := s.repo.GetFullSamples(ctx, filter)
	if err != nil {
		return nil, fmt.Errorf("load samples: %w", err)
	}
	if len(samples) == 0 {
		return nil, fmt.Errorf("no valid samples for training")
	}

	// Преобразуем в плоскую структуру
	flatData := make([]FlatRecord, 0, len(samples))
	for _, sample := range samples {
		record, err := s.flattenSample(sample)
		if err != nil {
			return nil, fmt.Errorf("flatten sample %d: %w", sample.Sample.ID, err)
		}
		flatData = append(flatData, *record)
	}

	// Вычисляем параметры нормализации
	featureParams, targetParams := s.computeNormParams(flatData)

	// Нормализуем данные
	normalized := s.normalizeData(flatData, featureParams, targetParams)

	// Собираем результат
	result := &NormalizationResult{
		Samples:       normalized,
		FeatureParams: featureParams,
		TargetParams:  targetParams,
		FeatureOrder:  getSortedKeys(featureParams),
		TargetOrder:   getSortedKeys(targetParams),
	}

	// Экспорт в CSV (СЫРЫЕ данные!)
	if err := s.exportRawToCSV(flatData, result.FeatureOrder, result.TargetOrder, outputCSVPath); err != nil {
		return nil, fmt.Errorf("export raw csv: %w", err)
	}

	// Сохраняем параметры нормализации
	if err := s.exportParamsJSON(result, outputParamsPath); err != nil {
		return nil, fmt.Errorf("export params: %w", err)
	}

	return result, nil
}

func (s *NormalizationService) exportRawToCSV(
	data []FlatRecord,
	featureOrder, targetOrder []string,
	filepath string,
) error {
	file, err := os.Create(filepath)
	if err != nil {
		return err
	}
	defer file.Close()

	writer := csv.NewWriter(file)
	defer writer.Flush()

	header := []string{"sample_id"}
	header = append(header, featureOrder...)
	header = append(header, targetOrder...)
	if err := writer.Write(header); err != nil {
		return err
	}

	for _, rec := range data {
		row := []string{fmt.Sprintf("%d", rec.SampleID)}

		for _, fname := range featureOrder {
			val := rec.Features[fname]
			if math.IsNaN(val) || math.IsInf(val, 0) {
				row = append(row, "0.0")
			} else {
				row = append(row, fmt.Sprintf("%.8f", val))
			}
		}
		for _, tname := range targetOrder {
			val := rec.Targets[tname]
			if math.IsNaN(val) || math.IsInf(val, 0) {
				row = append(row, "0.0")
			} else {
				row = append(row, fmt.Sprintf("%.8f", val))
			}
		}

		if err := writer.Write(row); err != nil {
			return err
		}
	}

	return nil
}

func (s *NormalizationService) exportParamsJSON(
	result *NormalizationResult,
	filepath string,
) error {
	type ExportParams struct {
		FeatureParams map[string]NormParams `json:"feature_params"`
		TargetParams  map[string]NormParams `json:"target_params"`
		FeatureOrder  []string              `json:"feature_order"`
		TargetOrder   []string              `json:"target_order"`
	}

	params := ExportParams{
		FeatureParams: result.FeatureParams,
		TargetParams:  result.TargetParams,
		FeatureOrder:  result.FeatureOrder,
		TargetOrder:   result.TargetOrder,
	}

	data, err := json.MarshalIndent(params, "", "  ")
	if err != nil {
		return fmt.Errorf("marshal params JSON: %w", err)
	}

	return os.WriteFile(filepath, data, 0644)
}

// FlatRecord плоская запись для одного образца
type FlatRecord struct {
	SampleID int64
	Features map[string]float64
	Targets  map[string]float64
}

// flattenSample преобразует ExportFullSample в плоские признаки и таргеты
// flattenSample преобразует ExportFullSample в плоские признаки и таргеты
// 🔧 ИСПРАВЛЕНО: добавлен расчёт средневзвешенных плотностей (как в extractFeatures)
func (s *NormalizationService) flattenSample(
	sample models.ExportFullSample,
) (*FlatRecord, error) {
	record := &FlatRecord{
		SampleID: sample.Sample.ID,
		Features: make(map[string]float64),
		Targets:  make(map[string]float64),
	}

	ingredientCache := make(map[int64]*models.Ingredient)

	var bitumenMass, aggregateMass, fillerMass, modifierMass float64
	// 🔧 Переменные для расчёта средневзвешенных плотностей
	var aggDensitySum, aggMassSum, bitDensitySum, bitMassSum float64

	for _, comp := range sample.Recipe {
		ing, ok := ingredientCache[comp.IngredientID]
		if !ok {
			var err error
			ing, err = s.repo.GetIngredient(context.Background(), comp.IngredientID)
			if err != nil {
				log.Printf("⚠️ Warning: could not load ingredient %d: %v", comp.IngredientID, err)
				continue
			}
			ingredientCache[comp.IngredientID] = ing
		}

		catName, known := s.categoryCache[ing.CategoryID]
		if !known {
			log.Printf("⚠️ Warning: unknown category_id %d for ingredient %d", ing.CategoryID, ing.ID)
			continue
		}

		// 🔧 Получаем эффективную плотность (как в extractFeatures)
		density := getEffectiveDensity(comp)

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
	}

	// Базовые массовые признаки
	record.Features["bitumen_mass"] = bitumenMass
	record.Features["aggregate_mass"] = aggregateMass
	record.Features["filler_mass"] = fillerMass
	record.Features["modifier_mass"] = modifierMass
	record.Features["total_mass"] = bitumenMass + aggregateMass + fillerMass + modifierMass

	// Отношения
	if record.Features["total_mass"] > 1e-10 {
		record.Features["bitumen_ratio"] = bitumenMass / record.Features["total_mass"]
		record.Features["modifier_ratio"] = modifierMass / record.Features["total_mass"]
		record.Features["filler_ratio"] = fillerMass / record.Features["total_mass"]
		record.Features["aggregate_ratio"] = aggregateMass / record.Features["total_mass"]
	}

	// 🔧 Рассчитываем средневзвешенные плотности по категориям (как в extractFeatures!)
	if aggMassSum > 1e-10 {
		record.Features["aggregate_density"] = aggDensitySum / aggMassSum
	}
	if bitMassSum > 1e-10 {
		record.Features["bitumen_density"] = bitDensitySum / bitMassSum
	}

	// Параметры замешивания
	if sample.MixingParams != nil {
		record.Features["mix_total_mass"] = sample.MixingParams.TotalMixMassKg
		record.Features["mix_bitumen_mass"] = sample.MixingParams.BitumenMassKg
		record.Features["mix_pav_present"] = boolToFloat(sample.MixingParams.PAVPresent)
		if sample.MixingParams.PAVPercentInBitumen.Valid {
			record.Features["mix_pav_percent"] = sample.MixingParams.PAVPercentInBitumen.Float64
		}
	}

	// Содержание фракций
	for _, frac := range sample.FractionContent {
		key := fmt.Sprintf("fraction_%d", frac.IngredientID)
		record.Features[key] = frac.FractionPercent
	}

	// Тип смеси (one-hot)
	switch sample.Sample.MixtureType {
	case "A":
		record.Features["mixture_A"] = 1.0
	case "B":
		record.Features["mixture_B"] = 1.0
	case "C":
		record.Features["mixture_C"] = 1.0
	case "D":
		record.Features["mixture_D"] = 1.0
	case "E":
		record.Features["mixture_E"] = 1.0
	}

	// Гранулометрия — 12 сит
	record.Features["sieve_45"] = sample.Granulometric.Sieve45
	record.Features["sieve_315"] = sample.Granulometric.Sieve315
	record.Features["sieve_224"] = sample.Granulometric.Sieve224
	record.Features["sieve_16"] = sample.Granulometric.Sieve16
	record.Features["sieve_112"] = sample.Granulometric.Sieve112
	record.Features["sieve_8"] = sample.Granulometric.Sieve8
	record.Features["sieve_56"] = sample.Granulometric.Sieve56
	record.Features["sieve_4"] = sample.Granulometric.Sieve4
	record.Features["sieve_2"] = sample.Granulometric.Sieve2
	record.Features["sieve_1"] = sample.Granulometric.Sieve1
	record.Features["sieve_063"] = sample.Granulometric.Sieve063
	record.Features["sieve_0063"] = sample.Granulometric.Sieve0063

	// Целевые переменные
	for _, res := range sample.TestResults {
		targetName, ok := s.targetNameCache[res.TargetPropertyID]
		if !ok || targetName == "" {
			targetName = fmt.Sprintf("target_%d", res.TargetPropertyID)
			log.Printf("⚠️ Warning: target_property_id %d not in cache, using fallback: %s",
				res.TargetPropertyID, targetName)
		}
		record.Targets[targetName] = res.ActualValue
	}

	return record, nil
}

// computeNormParams вычисляет параметры Z-score нормализации
func (s *NormalizationService) computeNormParams(
	data []FlatRecord,
) (featureParams, targetParams map[string]NormParams) {
	featureParams = make(map[string]NormParams)
	targetParams = make(map[string]NormParams)

	featureNames := make(map[string]struct{})
	targetNames := make(map[string]struct{})
	for _, rec := range data {
		for k := range rec.Features {
			featureNames[k] = struct{}{}
		}
		for k := range rec.Targets {
			targetNames[k] = struct{}{}
		}
	}

	for fname := range featureNames {
		values := extractValues(data, func(r FlatRecord) (float64, bool) {
			v, ok := r.Features[fname]
			return v, ok
		})
		mean, std := calcZScoreParams(values)
		featureParams[fname] = NormParams{
			FeatureName: fname,
			Mean:        mean,
			Std:         std,
			Method:      "zscore",
		}
	}

	for tname := range targetNames {
		values := extractValues(data, func(r FlatRecord) (float64, bool) {
			v, ok := r.Targets[tname]
			return v, ok
		})
		mean, std := calcZScoreParams(values)
		targetParams[tname] = NormParams{
			FeatureName: tname,
			Mean:        mean,
			Std:         std,
			Method:      "zscore",
		}
	}

	return featureParams, targetParams
}

func (s *NormalizationService) normalizeData(
	data []FlatRecord,
	featureParams, targetParams map[string]NormParams,
) []NormalizedSample {
	result := make([]NormalizedSample, 0, len(data))

	for _, rec := range data {
		ns := NormalizedSample{
			SampleID: rec.SampleID,
			Features: make(map[string]float64),
			Targets:  make(map[string]float64),
		}

		for fname, val := range rec.Features {
			if p, ok := featureParams[fname]; ok {
				ns.Features[fname] = applyZScore(val, p.Mean, p.Std)
			} else {
				ns.Features[fname] = val
			}
		}

		for tname, val := range rec.Targets {
			ns.Targets[tname] = val
		}

		result = append(result, ns)
	}

	return result
}

// DenormalizeTarget обратное преобразование прогноза
func DenormalizeTarget(normalizedValue float64, params NormParams) float64 {
	if params.Std < 1e-10 {
		return normalizedValue
	}
	return normalizedValue*params.Std + params.Mean
}

// TransformOne применяет сохранённые параметры к новому образцу
func (s *NormalizationService) TransformOne(
	sample *models.ExportFullSample,
	params map[string]NormParams,
) (map[string]float64, error) {
	record, err := s.flattenSample(*sample)
	if err != nil {
		return nil, err
	}

	normalized := make(map[string]float64)
	for fname, val := range record.Features {
		if p, ok := params[fname]; ok {
			normalized[fname] = applyZScore(val, p.Mean, p.Std)
		} else {
			normalized[fname] = val
		}
	}

	return normalized, nil
}

func extractValues(data []FlatRecord, getter func(FlatRecord) (float64, bool)) []float64 {
	values := make([]float64, 0, len(data))
	for _, rec := range data {
		if v, ok := getter(rec); ok {
			values = append(values, v)
		}
	}
	return values
}

func calcZScoreParams(values []float64) (mean, std float64) {
	n := len(values)
	if n == 0 {
		return 0, 1
	}

	sum := 0.0
	for _, v := range values {
		sum += v
	}
	mean = sum / float64(n)

	if n < 2 {
		return mean, 1
	}

	variance := 0.0
	for _, v := range values {
		d := v - mean
		variance += d * d
	}
	std = math.Sqrt(variance / float64(n-1))

	if std < 1e-10 {
		std = 1.0
	}
	return mean, std
}

func applyZScore(value, mean, std float64) float64 {
	if std < 1e-10 {
		return 0
	}
	return (value - mean) / std
}

func getSortedKeys(m map[string]NormParams) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return keys
}

func formatParams(params map[string]NormParams) string {
	lines := make([]string, 0, len(params))
	for name, p := range params {
		lines = append(lines, fmt.Sprintf(`    "%s": {"mean": %.8f, "std": %.8f}`,
			name, p.Mean, p.Std))
	}
	return strings.Join(lines, ",\n")
}
