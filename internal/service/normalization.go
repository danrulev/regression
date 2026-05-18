// service/normalization_service.go
package service

import (
	"context"
	"encoding/csv"
	"encoding/json"
	"fmt"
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
	repo *repository.Repository
}

func NewNormalizationService(repo *repository.Repository) *NormalizationService {
	return &NormalizationService{repo: repo}
}

// PrepareForPython основная публичная функция:
// 1. Загружает валидные образцы из БД
// 2. Нормализует признаки
// 3. Экспортирует в CSV для Python
// 4. Возвращает параметры нормализации для инференса
func (s *NormalizationService) PrepareForPython(
	ctx context.Context,
	outputCSVPath string,
	outputParamsPath string,
) (*NormalizationResult, error) {
	// 1. Загружаем данные
	samples, err := s.repo.GetFullSamples(ctx)
	if err != nil {
		return nil, fmt.Errorf("load samples: %w", err)
	}
	if len(samples) == 0 {
		return nil, fmt.Errorf("no valid samples for training")
	}

	// 2. Преобразуем в плоскую структуру (СЫРЫЕ данные)
	flatData := make([]FlatRecord, 0, len(samples))
	for _, sample := range samples {
		record, err := s.flattenSample(sample)
		if err != nil {
			return nil, fmt.Errorf("flatten sample %d: %w", sample.Sample.ID, err)
		}
		flatData = append(flatData, *record)
	}

	// 3. Вычисляем параметры нормализации (Z-score) на основе СЫРЫХ данных
	featureParams, targetParams := s.computeNormParams(flatData)

	// 4. Нормализуем данные только для внутреннего использования (если нужно вернуть результат)
	// Но для CSV мы будем использовать СЫРЫЕ данные!
	normalized := s.normalizeData(flatData, featureParams, targetParams)

	// 5. Собираем результат
	result := &NormalizationResult{
		Samples:       normalized, // Это нормализованные данные (для Go-тестов, если нужно)
		FeatureParams: featureParams,
		TargetParams:  targetParams,
		FeatureOrder:  getSortedKeys(featureParams),
		TargetOrder:   getSortedKeys(targetParams),
	}

	// 6. 🔧 КРИТИЧНО: Экспортируем в CSV СЫРЫЕ данные, а не нормализованные!
	// Python должен видеть реальные физические величины, чтобы правильно обучиться и посчитать свои mean/std.
	if err := s.exportRawToCSV(flatData, result.FeatureOrder, result.TargetOrder, outputCSVPath); err != nil {
		return nil, fmt.Errorf("export raw csv: %w", err)
	}

	// 7. Сохраняем параметры нормализации (вычисленные из сырых данных) для инференса в Go
	if err := s.exportParamsJSON(result, outputParamsPath); err != nil {
		return nil, fmt.Errorf("export params: %w", err)
	}

	return result, nil
}

// exportRawToCSV сохраняет СЫРЫЕ данные в формате для pandas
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

	// Заголовок
	header := []string{"sample_id"}
	header = append(header, featureOrder...)
	header = append(header, targetOrder...)
	if err := writer.Write(header); err != nil {
		return err
	}

	// Данные (СЫРЫЕ!)
	for _, rec := range data {
		row := []string{fmt.Sprintf("%d", rec.SampleID)}

		// Признаки
		for _, fname := range featureOrder {
			val := rec.Features[fname]
			// Обработка NaN/Inf для CSV
			if math.IsNaN(val) || math.IsInf(val, 0) {
				row = append(row, "0.0")
			} else {
				row = append(row, fmt.Sprintf("%.8f", val))
			}
		}
		// Таргеты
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
func (s *NormalizationService) flattenSample(
	sample models.ExportFullSample,
) (*FlatRecord, error) {
	record := &FlatRecord{
		SampleID: sample.Sample.ID,
		Features: make(map[string]float64),
		Targets:  make(map[string]float64),
	}

	// Группируем массы по категориям
	var bitumenMass, aggregateMass, fillerMass, modifierMass float64

	for _, comp := range sample.Recipe {
		ing, err := s.repo.GetIngredient(context.Background(), comp.IngredientID)
		if err != nil {
			continue // пропускаем неизвестные ингредиенты
		}

		// Сохраняем плотности компонентов если указаны
		if comp.Density != nil {
			switch ing.CategoryID {
			case 2: // binder
				record.Features["bitumen_density"] = *comp.Density
			case 1: // aggregate
				record.Features["aggregate_density"] = *comp.Density
			}
		}

		// Суммируем массы по категориям
		switch ing.CategoryID {
		case 1:
			aggregateMass += comp.MassKg
		case 2:
			bitumenMass += comp.MassKg
		case 3:
			fillerMass += comp.MassKg
		case 4:
			modifierMass += comp.MassKg
		}
	}

	// Базовые массовые признаки
	record.Features["bitumen_mass"] = bitumenMass
	record.Features["aggregate_mass"] = aggregateMass
	record.Features["filler_mass"] = fillerMass
	record.Features["modifier_mass"] = modifierMass
	record.Features["total_mass"] = bitumenMass + aggregateMass + fillerMass + modifierMass

	// Отношения (важные для регрессии)
	if record.Features["total_mass"] > 0 {
		record.Features["bitumen_ratio"] = bitumenMass / record.Features["total_mass"]
		record.Features["modifier_ratio"] = modifierMass / record.Features["total_mass"]
	}

	// Взвешенная активность модификаторов
	modifierActivity := 0.0
	if modifierMass > 0 {
		weightedSum := 0.0
		for _, comp := range sample.Recipe {
			if comp.MassKg == 0 {
				continue
			}
			ing, err := s.repo.GetIngredient(context.Background(), comp.IngredientID)
			if err != nil || ing.CategoryID != 4 {
				continue
			}
			// Берём средний коэффициент активности по всем свойствам
			avgCoef := 1.0
			count := 0
			for _, coef := range sample.Coefficients {
				if coef.IngredientID == comp.IngredientID {
					avgCoef += coef.ActivityCoef
					count++
				}
			}
			if count > 0 {
				avgCoef = avgCoef / float64(count)
			}
			weightedSum += comp.MassKg * avgCoef
		}
		modifierActivity = weightedSum / modifierMass
	}
	record.Features["modifier_activity"] = modifierActivity

	// Гранулометрия
	record.Features["sieve_0071"] = sample.Granulometric.Sieve0071
	record.Features["sieve_0315"] = sample.Granulometric.Sieve0315
	record.Features["sieve_0630"] = sample.Granulometric.Sieve0630
	record.Features["sieve_2500"] = sample.Granulometric.Sieve2500
	record.Features["sieve_5000"] = sample.Granulometric.Sieve5000
	record.Features["sieve_10000"] = sample.Granulometric.Sieve10000

	// Целевые переменные
	for _, res := range sample.TestResults {
		switch res.TargetPropertyID {
		case 1:
			record.Targets["strength_mpa"] = res.PropertyValue
		case 2:
			record.Targets["density_gcm3"] = res.PropertyValue
		case 3:
			record.Targets["water_resistance"] = res.PropertyValue
		}
	}

	return record, nil
}

// computeNormParams вычисляет параметры Z-score нормализации
func (s *NormalizationService) computeNormParams(
	data []FlatRecord,
) (featureParams, targetParams map[string]NormParams) {
	featureParams = make(map[string]NormParams)
	targetParams = make(map[string]NormParams)

	// Собираем все имена признаков и таргетов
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

	// Вычисляем mean/std для признаков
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

	// Вычисляем mean/std для таргетов (нормализуем только для обучения)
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

// normalizeData применяет нормализацию к данным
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
			// Таргеты не нормализуем — оставляем в исходных единицах
			// чтобы Python-модель предсказывала в понятных величинах
			ns.Targets[tname] = val
		}

		result = append(result, ns)
	}

	return result
}

// exportToCSV сохраняет данные в формате для pandas
func (s *NormalizationService) exportToCSV(
	result *NormalizationResult,
	filepath string,
) error {
	file, err := os.Create(filepath)
	if err != nil {
		return err
	}
	defer file.Close()

	writer := csv.NewWriter(file)
	defer writer.Flush()

	// Заголовок
	header := []string{"sample_id"}
	header = append(header, result.FeatureOrder...)
	header = append(header, result.TargetOrder...)
	if err := writer.Write(header); err != nil {
		return err
	}

	// Данные
	for _, sample := range result.Samples {
		row := []string{fmt.Sprintf("%d", sample.SampleID)}

		// Признаки в фиксированном порядке
		for _, fname := range result.FeatureOrder {
			row = append(row, fmt.Sprintf("%.8f", sample.Features[fname]))
		}
		// Таргеты в фиксированном порядке
		for _, tname := range result.TargetOrder {
			row = append(row, fmt.Sprintf("%.8f", sample.Targets[tname]))
		}

		if err := writer.Write(row); err != nil {
			return err
		}
	}

	return nil
}

// DenormalizeTarget обратное преобразование прогноза (для интерпретации)
func DenormalizeTarget(normalizedValue float64, params NormParams) float64 {
	if params.Std < 1e-10 {
		return normalizedValue
	}
	return normalizedValue*params.Std + params.Mean
}

// TransformOne применяет сохранённые параметры к новому образцу (инференс)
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

// ============ Вспомогательные функции ============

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
