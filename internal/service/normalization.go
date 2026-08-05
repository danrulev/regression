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

type NormParams struct {
	FeatureName string  `json:"feature_name"`
	Mean        float64 `json:"mean"`
	Std         float64 `json:"std"`
	Method      string  `json:"method"`
}

type NormalizationResult struct {
	Samples       []NormalizedSample    `json:"samples"`
	FeatureParams map[string]NormParams `json:"feature_params"`
	TargetParams  map[string]NormParams `json:"target_params"`
	FeatureOrder  []string              `json:"feature_order"`
	TargetOrder   []string              `json:"target_order"`
}

type NormalizedSample struct {
	SampleID int64              `json:"sample_id"`
	Features map[string]float64 `json:"features"`
	Targets  map[string]float64 `json:"targets"`
}

type NormalizationService struct {
	repo *repository.Repository
}

func NewNormalizationService(repo *repository.Repository) *NormalizationService {
	return &NormalizationService{repo: repo}
}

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

	flatData := make([]FlatRecord, 0, len(samples))
	for _, sample := range samples {
		record, err := s.flattenSample(sample)
		if err != nil {
			return nil, fmt.Errorf("flatten sample %d: %w", sample.Sample.ID, err)
		}
		flatData = append(flatData, *record)
	}

	featureParams, targetParams := s.computeNormParams(flatData)

	if err := s.exportRawToCSV(flatData, getSortedKeys(featureParams), getSortedKeys(targetParams), outputCSVPath); err != nil {
		return nil, fmt.Errorf("export raw csv: %w", err)
	}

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
				row = append(row, "")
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

func (s *NormalizationService) exportParamsJSON(result *NormalizationResult, filepath string) error {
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

type FlatRecord struct {
	SampleID int64
	Features map[string]float64
	Targets  map[string]float64
}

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

	totalMass := aggregateContent + bitumenContent + fillerContent + modifierContent

	// 1. СОСТАВЫ (aggregate_content убираем из признаков, чтобы избежать линейной зависимости Sum=100%)
	record.Features["bitumen_content"] = bitumenContent
	record.Features["filler_content"] = fillerContent
	record.Features["modifier_content"] = modifierContent

	// 2. ОТНОШЕНИЯ (Критически важны для асфальтобетона)
	if bitumenContent > 1e-10 {
		record.Features["dust_binder_ratio"] = fillerContent / bitumenContent
	}
	if aggregateContent > 1e-10 {
		record.Features["bitumen_agg_ratio"] = bitumenContent / aggregateContent
	}
	if fillerContent > 1e-10 {
		record.Features["bitumen_filler_ratio"] = bitumenContent / fillerContent
	}

	// 3. НЕЛИНЕЙНОСТЬ (Парабола битума)
	record.Features["bitumen_content_sq"] = bitumenContent * bitumenContent

	// 4. СЫРЫЕ СИТА (Оставляем как есть, не пытаемся дробить на фракции, чтобы не внести ошибки формата)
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

	// 5. ТЕОРЕТИЧЕСКАЯ ПЛОТНОСТЬ (Rule of Mixtures)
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

	vTotal := vAgg + vBit + vFill
	rhoTheor := 0.0
	if vTotal > 1e-10 {
		rhoTheor = totalMass / vTotal
	}
	record.Features["theoretical_density"] = rhoTheor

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

func (s *NormalizationService) computeNormParams(data []FlatRecord) (featureParams, targetParams map[string]NormParams) {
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
		values := extractValues(data, func(r FlatRecord) (float64, bool) { v, ok := r.Features[fname]; return v, ok })
		mean, std := calcZScoreParams(values)
		featureParams[fname] = NormParams{FeatureName: fname, Mean: mean, Std: std, Method: "zscore"}
	}

	for tname := range targetNames {
		values := extractValues(data, func(r FlatRecord) (float64, bool) { v, ok := r.Targets[tname]; return v, ok })
		mean, std := calcZScoreParams(values)
		targetParams[tname] = NormParams{FeatureName: tname, Mean: mean, Std: std, Method: "zscore"}
	}
	return featureParams, targetParams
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

func getSortedKeys(m map[string]NormParams) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return keys
}
