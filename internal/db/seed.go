package db

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regression/internal/models"
	"regression/internal/repository"
	"time"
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

	now := time.Now().Unix()
	inserted := 0

	for _, seed := range seeds {
		// 1. Формируем состав рецепта (с автоматическим созданием ингредиентов)
		composition := make([]models.RecipeComposition, 0, len(seed.Recipe))
		for _, comp := range seed.Recipe {

			// 🔥 ИСПОЛЬЗУЕМ НОВЫЙ МЕТОД CreateOrGetIngredient
			ing, err := repo.CreateOrGetIngredient(ctx, comp.IngredientName, comp.CategoryName, comp.Density)
			if err != nil {
				return fmt.Errorf("resolve ingredient %s: %w", comp.IngredientName, err)
			}

			composition = append(composition, models.RecipeComposition{
				IngredientID: ing.ID,
				Density:      nil, // Оставляем nil, чтобы использовалась справочная плотность из БД
				MassKg:       comp.MassKg,
			})
		}

		// 2. Формируем результаты испытаний
		results := make([]models.TestResult, 0, len(seed.TestResults))
		for _, res := range seed.TestResults {
			prop, err := repo.GetTargetPropertyByName(ctx, res.TargetProperty)
			if err != nil {
				return fmt.Errorf("find target property %s: %w", res.TargetProperty, err)
			}
			results = append(results, models.TestResult{
				TargetPropertyID: prop.ID,
				PropertyValue:    res.PropertyValue,
				CreatedAt:        now,
			})
		}

		// 3. Собираем запрос на создание образца
		req := models.CreateFullSample{
			Sample: models.Sample{
				Name:               seed.Sample.Name,
				IsValidForTraining: seed.Sample.IsValidForTraining == 1,
				CreatedAt:          now,
				UpdatedAt:          now,
			},
			Recipe:        composition,
			Granulometric: seed.Granulometric.toModel(),
			TestResults:   results,
		}

		if err := repo.CreateFullSample(ctx, req); err != nil {
			return fmt.Errorf("create sample %s: %w", seed.Sample.Name, err)
		}
		inserted++
	}

	fmt.Printf("✓ Seeded %d samples\n", inserted)
	return nil
}

// toModel вспомогательный метод конвертации
func (g GranulometricSeed) toModel() models.Granulometric {
	return models.Granulometric{
		Sieve31500: g.Sieve31500,
		Sieve22400: g.Sieve22400,
		Sieve16000: g.Sieve16000,
		Sieve11200: g.Sieve11200,
		Sieve8000:  g.Sieve8000,
		Sieve5600:  g.Sieve5600,
		Sieve4000:  g.Sieve4000,
		Sieve2000:  g.Sieve2000,
		Sieve0125:  g.Sieve0125,
		Sieve0063:  g.Sieve0063,
	}
}

// ============ Seed-структуры ============

type SampleSeed struct {
	Name               string `json:"name"`
	IsValidForTraining int64  `json:"is_valid_for_training"`
}

type RecipeSeed struct {
	IngredientName string  `json:"ingredient_name"`
	CategoryName   string  `json:"category_name"` // 🆕 НОВОЕ: aggregate, binder, filler, modifier
	Density        float64 `json:"density"`       // 🆕 ИЗМЕНЕНО: float64 (вместо *float64), т.к. в БД NOT NULL
	MassKg         float64 `json:"mass_kg"`
}

type GranulometricSeed struct {
	Sieve31500 float64 `json:"sieve_31500"` // 31.5 мм
	Sieve22400 float64 `json:"sieve_22400"` // 22.4 мм
	Sieve16000 float64 `json:"sieve_16000"` // 16.0 мм
	Sieve11200 float64 `json:"sieve_11200"` // 11.2 мм
	Sieve8000  float64 `json:"sieve_8000"`  // 8.0 мм
	Sieve5600  float64 `json:"sieve_5600"`  // 5.6 мм
	Sieve4000  float64 `json:"sieve_4000"`  // 4.0 мм
	Sieve2000  float64 `json:"sieve_2000"`  // 2.0 мм
	Sieve0125  float64 `json:"sieve_0125"`  // 0.125 мм
	Sieve0063  float64 `json:"sieve_0063"`  // 0.063 мм
}

type ResultSeed struct {
	TargetProperty string  `json:"target_property"`
	PropertyValue  float64 `json:"property_value"`
}

type FullSampleSeed struct {
	Sample        SampleSeed        `json:"sample"`
	Granulometric GranulometricSeed `json:"granulometric"`
	Recipe        []RecipeSeed      `json:"recipe"`
	TestResults   []ResultSeed      `json:"test_results"`
}
