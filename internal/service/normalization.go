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

// PrepareForPython основная публичная функция
func (s *NormalizationService) PrepareForPython(
	ctx context.Context,
	outputCSVPath string,
	outputParamsPath string,
) (*NormalizationResult, error) {
	samples, err := s.repo.GetFullSamples(ctx)
	if err != nil {
		return nil, fmt.Errorf("load samples: %w", err)
	}
	if len(samples) == 0 {
		return nil, fmt.Errorf("no valid samples for training")
	}

	// 1. Преобразуем в плоскую структуру (СЫРЫЕ данные в долях %)
	flatData := make([]FlatRecord, 0, len(samples))
	for _, sample := range samples {
		record, err := s.flattenSample(sample)
		if err != nil {
			return nil, fmt.Errorf("flatten sample %d: %w", sample.Sample.ID, err)
		}
		flatData = append(flatData, *record)
	}

	// 2. Вычисляем параметры нормализации (Z-score) на основе СЫРЫХ данных
	featureParams, targetParams := s.computeNormParams(flatData)

	// 3. Экспортируем СЫРЫЕ данные в CSV для Python
	if err := s.exportRawToCSV(flatData, getSortedKeys(featureParams), getSortedKeys(targetParams), outputCSVPath); err != nil {
		return nil, fmt.Errorf("export raw csv: %w", err)
	}

	// 4. Сохраняем параметры нормализации для ИНФЕРЕНСА в Go
	result := &NormalizationResult{
		FeatureParams: featureParams,
		TargetParams:  targetParams,
		FeatureOrder:  getSortedKeys(featureParams),
		TargetOrder:   getSortedKeys(targetParams),
	}

	if err := s.exportParamsJSON(result, outputParamsPath); err != nil {
		return nil, fmt.Errorf("export params: %w", err)
	}

	return result, nil
}

// exportRawToCSV сохраняет СЫРЫЕ данные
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
				row = append(row, "") // Пустая строка для NaN, чтобы pandas распознал как NaN
			} else {
				row = append(row, fmt.Sprintf("%.8f", val))
			}
		}
		for _, tname := range targetOrder {
			val := rec.Targets[tname]
			if math.IsNaN(val) || math.IsInf(val, 0) {
				row = append(row, "")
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

// flattenSample преобразует ExportFullSample в плоские признаки
// ВАЖНО: Использует ContentPct (доли %) из нового репозитория
func (s *NormalizationService) flattenSample(
	sample models.ExportFullSample,
) (*FlatRecord, error) {
	record := &FlatRecord{
		SampleID: sample.Sample.ID,
		Features: make(map[string]float64),
		Targets:  make(map[string]float64),
	}

	var bitumenContent, aggregateContent, fillerContent, modifierContent float64
	var bitumenDensity, aggregateDensity, fillerDensity float64

	// Для расчета модуля крупности и SSA нам нужны данные по ситам
	// Предполагаем, что SieveXXX - это % ОСТАТКА на сите (Retained)
	// Если у вас % ПРОХОДА (Passing), логику SSA нужно будет инвертировать

	sieves := []struct {
		sizeMm float64
		val    float64
	}{
		{31.5, sample.Granulometric.Sieve31500},
		{22.4, sample.Granulometric.Sieve22400},
		{16.0, sample.Granulometric.Sieve16000},
		{11.2, sample.Granulometric.Sieve11200},
		{8.0, sample.Granulometric.Sieve8000},
		{5.6, sample.Granulometric.Sieve5600},
		{4.0, sample.Granulometric.Sieve4000},
		{2.0, sample.Granulometric.Sieve2000},
		{0.125, sample.Granulometric.Sieve0125},
		{0.063, sample.Granulometric.Sieve0063},
	}

	for _, comp := range sample.Recipe {
		ing, err := s.repo.GetIngredient(context.Background(), comp.IngredientID)
		if err != nil {
			continue
		}

		dens := 1.0
		if comp.Density != nil && *comp.Density > 0 {
			dens = *comp.Density
		}

		switch ing.CategoryID {
		case 1: // aggregate
			aggregateContent += comp.ContentPct
			// Берем средневзвешенную или последнюю плотность, если щебень разный
			aggregateDensity = dens
		case 2: // binder
			bitumenContent += comp.ContentPct
			bitumenDensity = dens
		case 3: // filler
			fillerContent += comp.ContentPct
			fillerDensity = dens
		case 4: // modifier
			modifierContent += comp.ContentPct
		}
	}

	mineralContent := aggregateContent + fillerContent
	totalMass := mineralContent + bitumenContent + modifierContent

	// 1. Базовые признаки состава (Без aggregate_content для избежания коллинеарности)
	record.Features["bitumen_content"] = bitumenContent
	record.Features["filler_content"] = fillerContent
	record.Features["modifier_content"] = modifierContent

	// 2. Относительные доли
	if totalMass > 1e-10 {
		record.Features["bitumen_ratio"] = bitumenContent / totalMass
		record.Features["filler_ratio"] = fillerContent / totalMass
		record.Features["modifier_ratio"] = modifierContent / totalMass
	}

	// 3. Нелинейные признаки (Квадраты)
	record.Features["bitumen_content_sq"] = bitumenContent * bitumenContent
	record.Features["filler_content_sq"] = fillerContent * fillerContent

	// 4. Гранулометрия (сырые значения)
	record.Features["sieve_31500"] = sample.Granulometric.Sieve31500
	record.Features["sieve_22400"] = sample.Granulometric.Sieve22400
	record.Features["sieve_16000"] = sample.Granulometric.Sieve16000
	record.Features["sieve_11200"] = sample.Granulometric.Sieve11200
	record.Features["sieve_8000"] = sample.Granulometric.Sieve8000
	record.Features["sieve_5600"] = sample.Granulometric.Sieve5600
	record.Features["sieve_4000"] = sample.Granulometric.Sieve4000
	record.Features["sieve_2000"] = sample.Granulometric.Sieve2000
	record.Features["sieve_0125"] = sample.Granulometric.Sieve0125
	record.Features["sieve_0063"] = sample.Granulometric.Sieve0063

	// 5. РАСЧЕТНЫЕ ФИЗИЧЕСКИЕ ПРИЗНАКИ

	// А. Теоретическая максимальная плотность (Rule of Mixtures)
	// V = m / rho
	vAgg := 0.0
	if aggregateDensity > 1e-10 {
		vAgg = aggregateContent / aggregateDensity
	}

	vBit := 0.0
	if bitumenDensity > 1e-10 {
		vBit = bitumenContent / bitumenDensity
	}

	vFill := 0.0
	if fillerDensity > 1e-10 {
		vFill = fillerContent / fillerDensity
	}

	// Объем модификатора часто мал или плотность близка к битуму, можно добавить если есть данные
	vMod := 0.0
	// if modifierDensity > 1e-10 { vMod = modifierContent / modifierDensity }

	vTotal := vAgg + vBit + vFill + vMod
	rhoTheor := 0.0
	if vTotal > 1e-10 {
		rhoTheor = totalMass / vTotal
	}
	record.Features["theoretical_density"] = rhoTheor

	// Б. Индекс площади поверхности (SSA Index)
	// Эвристика: вклад фракции обратно пропорционален размеру частиц.
	// Используем % ОСТАТКА на сите. Чем больше остатка на мелких ситах, тем выше SSA.
	ssaIndex := 0.0
	for _, s := range sieves {
		if s.sizeMm > 0 {
			// Весовой коэффициент: чем мельче сито, тем больше вклад в площадь
			// sqrt используется для смягчения влияния очень мелких частиц
			ssaIndex += s.val / math.Sqrt(s.sizeMm)
		}
	}
	record.Features["ssa_index"] = ssaIndex

	// В. Модуль крупности (Fineness Modulus approximation)
	// Взвешенная сумма размеров сит
	fmSum := 0.0
	totalSieveVal := 0.0
	for _, s := range sieves {
		fmSum += s.val * s.sizeMm
		totalSieveVal += s.val
	}
	fm := 0.0
	if totalSieveVal > 1e-10 {
		fm = fmSum / totalSieveVal
	}
	record.Features["fineness_modulus"] = fm

	// Г. Толщина битумной пленки (Bitumen Film Thickness proxy)
	// Отношение объема битума к площади поверхности минерального скелета
	// Чем тоньше пленка, тем хуже водостойкость, но может быть лучше сопротивление сдвигу (до предела)
	bitumenVolume := vBit
	mineralSurfaceAreaProxy := ssaIndex // Используем наш индекс как прокси площади

	bft := 0.0
	if mineralSurfaceAreaProxy > 1e-10 {
		bft = bitumenVolume / mineralSurfaceAreaProxy
	}
	record.Features["bitumen_film_thickness"] = bft

	// Целевые переменные
	for _, res := range sample.TestResults {
		switch res.TargetPropertyID {
		case 1:
			record.Targets["max_density"] = res.PropertyValue
		case 2:
			record.Targets["bulk_density"] = res.PropertyValue
		case 6:
			record.Targets["water_resistance"] = res.PropertyValue
		case 7:
			record.Targets["rut_depth_mm"] = res.PropertyValue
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

func getSortedKeys(m map[string]NormParams) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return keys
}
