package db

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regression/internal/models"
	"regression/internal/repository"
)

// Seed наполняет базу данными из JSON-файлов
func Seed(ctx context.Context, dataDir string, repo *repository.Repository) error {
	if err := seedFullSamples(ctx, dataDir, repo); err != nil {
		return fmt.Errorf("seed samples: %w", err)
	}

	fmt.Println("✓ Database seeded successfully")
	return nil
}

// seedFullSamples загружает образцы с рецептами и результатами
// Работает с обновлённой схемой: новые поля + новые таблицы
func seedFullSamples(ctx context.Context, dataDir string, repo *repository.Repository) error {
	file := filepath.Join(dataDir, "full_samples.json")
	data, err := os.ReadFile(file)
	if err != nil {
		return fmt.Errorf("read file: %w", err)
	}

	var seeds []FullSampleSeed
	if err := json.Unmarshal(data, &seeds); err != nil {
		return fmt.Errorf("parse JSON: %w", err)
	}

	inserted := 0

	for _, seed := range seeds {

		// ====================================================================
		// 1. Формируем состав рецепта (обновлённые поля)
		// ====================================================================

		recipe := make([]models.RecipeComponent, 0, len(seed.Recipe))
		for _, comp := range seed.Recipe {
			ingid, err := repo.GetOrCreateIngredient(ctx, comp.IngredientName, comp.CategoryID)
			if err != nil {
				return fmt.Errorf("find ingredient %s: %w", comp.IngredientName, err)
			}
			recipe = append(recipe, models.RecipeComponent{
				IngredientID:   ingid,
				AverageDensity: comp.AverageDensity,
				TrueDensity:    comp.TrueDensity,
				MassKgPerTon:   comp.MassKgPerTon,   // NEW: обязательное поле
				MassKgPerBatch: comp.MassKgPerBatch, // NEW: опционально (*float64)
			})
		}

		// ====================================================================
		// 2. Формируем результаты испытаний (новые поля)
		// ====================================================================

		testResults := make([]models.TestResultInput, 0, len(seed.TestResults))
		for _, res := range seed.TestResults {
			prop, err := repo.GetTargetPropertyByName(ctx, res.TargetProperty)
			if err != nil {
				return fmt.Errorf("find target property %s: %w", res.TargetProperty, err)
			}
			testResults = append(testResults, models.TestResultInput{
				TargetPropertyID: prop.ID,
				ActualValue:      res.ActualValue, // RENAMED: было PropertyValue
				RequiredMin:      res.RequiredMin, // NEW: опционально
				RequiredMax:      res.RequiredMax, // NEW: опционально
			})
		}

		// ====================================================================
		// 3. Формируем содержание фракций (НОВАЯ таблица)
		// ====================================================================

		fractionContent := make([]models.FractionContent, 0, len(seed.FractionContent))
		for _, frac := range seed.FractionContent {
			ing, err := repo.GetIngredientByName(ctx, frac.IngredientName)
			if err != nil {
				return fmt.Errorf("find ingredient %s for fraction: %w", frac.IngredientName, err)
			}
			fractionContent = append(fractionContent, models.FractionContent{
				IngredientID: ing.ID,
				Percent:      frac.Percent, // 0..100
			})
		}

		// ====================================================================
		// 4. Формируем параметры замешивания (НОВАЯ таблица)
		// ====================================================================

		var mixingParams *models.MixingParametersInput
		if seed.MixingParams != nil {
			mixingParams = &models.MixingParametersInput{
				TotalMixMassKg:      seed.MixingParams.TotalMixMassKg,
				BitumenMassKg:       seed.MixingParams.BitumenMassKg,
				PAVPresent:          seed.MixingParams.PAVPresent,
				PAVPercentInBitumen: seed.MixingParams.PAVPercentInBitumen, // *float64
			}
		}

		// ====================================================================
		// 5. Собираем CreateFullSample запрос (обновлённая структура)
		// ====================================================================

		req := models.CreateFullSample{
			Sample: models.SampleBase{
				Name:        seed.Sample.Name,
				MixtureType: seed.Sample.MixtureType, // NEW: "A", "B", "C", "D", "E"
				HasPAV:      seed.Sample.HasPAV,      // NEW
			},
			Recipe:          recipe,
			Granulometric:   seed.Granulometric.toModel(), // конвертер на 12 сит
			TestResults:     testResults,
			FractionContent: fractionContent, // NEW
			MixingParams:    mixingParams,    // NEW
		}

		if err := repo.CreateFullSample(ctx, req); err != nil {
			return fmt.Errorf("create sample: %w", err)
		}
		inserted++
	}

	fmt.Printf("✓ Seeded %d samples\n", inserted)
	return nil
}

// toModel конвертирует GranulometricSeed → GranulometricData (12 сит)
func (g GranulometricSeed) toModel() models.GranulometricData {
	return models.GranulometricData{
		Sieve45:   g.Sieve45,   // 45.0 мм
		Sieve315:  g.Sieve315,  // 31.5 мм
		Sieve224:  g.Sieve224,  // 22.4 мм
		Sieve16:   g.Sieve16,   // 16.0 мм
		Sieve112:  g.Sieve112,  // 11.2 мм
		Sieve8:    g.Sieve8,    // 8.0 мм
		Sieve56:   g.Sieve56,   // 5.6 мм
		Sieve4:    g.Sieve4,    // 4.0 мм
		Sieve2:    g.Sieve2,    // 2.0 мм
		Sieve1:    g.Sieve1,    // 1.0 мм
		Sieve063:  g.Sieve063,  // 0.63 мм
		Sieve0063: g.Sieve0063, // 0.063 мм
	}
}

// ============================================================================
// 📦 Seed-структуры (обновлённые под новую схему БД)
// ============================================================================

type SampleSeed struct {
	Name        string `json:"name"`
	MixtureType string `json:"mixture_type"` // NEW: "A", "B", "C", "D", "E"
	HasPAV      bool   `json:"has_pav"`      // NEW: наличие ПАВ
}

type RecipeSeed struct {
	IngredientName string   `json:"ingredient_name"`
	CategoryID     int64    `json:"category_id"`
	AverageDensity *float64 `json:"average_density,omitempty"`
	TrueDensity    *float64 `json:"true_density,omitempty"`
	MassKgPerTon   float64  `json:"mass_kg_per_ton"`             // NEW: обязательное (кг на тонну)
	MassKgPerBatch *float64 `json:"mass_kg_per_batch,omitempty"` // NEW: опциональное (кг на замес)
}

type GranulometricSeed struct {
	// 12 сит вместо 6 (cumulative passing, % по массе)
	Sieve45   float64 `json:"sieve_45"`   // 45.0 мм
	Sieve315  float64 `json:"sieve_315"`  // 31.5 мм
	Sieve224  float64 `json:"sieve_224"`  // 22.4 мм
	Sieve16   float64 `json:"sieve_16"`   // 16.0 мм
	Sieve112  float64 `json:"sieve_112"`  // 11.2 мм
	Sieve8    float64 `json:"sieve_8"`    // 8.0 мм
	Sieve56   float64 `json:"sieve_56"`   // 5.6 мм
	Sieve4    float64 `json:"sieve_4"`    // 4.0 мм
	Sieve2    float64 `json:"sieve_2"`    // 2.0 мм
	Sieve1    float64 `json:"sieve_1"`    // 1.0 мм
	Sieve063  float64 `json:"sieve_063"`  // 0.63 мм
	Sieve0063 float64 `json:"sieve_0063"` // 0.063 мм
}

type ResultSeed struct {
	TargetProperty string   `json:"target_property"`
	ActualValue    float64  `json:"actual_value"`           // RENAMED: было property_value
	RequiredMin    *float64 `json:"required_min,omitempty"` // NEW: мин. требование ГОСТ
	RequiredMax    *float64 `json:"required_max,omitempty"` // NEW: макс. требование ГОСТ
}

type FractionSeed struct {
	IngredientName string  `json:"ingredient_name"`
	Percent        float64 `json:"percent"` // 0..100
}

type MixingParamsSeed struct {
	TotalMixMassKg      float64  `json:"total_mix_mass_kg"`
	BitumenMassKg       float64  `json:"bitumen_mass_kg"`
	PAVPresent          bool     `json:"pav_present"`
	PAVPercentInBitumen *float64 `json:"pav_percent_in_bitumen,omitempty"`
}

type FullSampleSeed struct {
	Sample          SampleSeed        `json:"sample"`
	Granulometric   GranulometricSeed `json:"granulometric"`
	Recipe          []RecipeSeed      `json:"recipe"`
	TestResults     []ResultSeed      `json:"test_results"`
	FractionContent []FractionSeed    `json:"fraction_content,omitempty"` // NEW
	MixingParams    *MixingParamsSeed `json:"mixing_params,omitempty"`    // NEW
}
