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

func seedFullSamples(ctx context.Context, dataDir string, repo *repository.Repository) error {
	file := filepath.Join(dataDir, "full_samples.json") // исправлено: множественное число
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
		// 1. Формируем состав рецепта

		composition := make([]models.RecipeComposition, 0, len(seed.Recipe))
		for _, comp := range seed.Recipe {
			catID, err := repo.GetCategoryIDByName(ctx, comp.CategoryName)
			if err != nil {
				return fmt.Errorf("get category ID: %w", err)
			}
			if comp.Density == nil {
				newDensity := 1.0
				comp.Density = &newDensity
			}
			ingID, err := repo.GetOrCreateIngredient(ctx, comp.IngredientName, *comp.Density, catID)
			if err != nil {
				return fmt.Errorf("find ingredient %s: %w", comp.IngredientName, err)
			}
			composition = append(composition, models.RecipeComposition{
				IngredientID: ingID,
				Density:      comp.Density,
				ContentPct:   comp.ContentPct,
				CategoryID:   catID,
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
				// SampleID проставится в репозитории
			})
		}

		// 3. Собираем запрос
		req := models.CreateFullSample{
			Sample: models.Sample{
				Name:               seed.Sample.Name,
				Type:               seed.Sample.Type,
				IsValidForTraining: seed.Sample.IsValidForTraining == 1,
				CreatedAt:          now,
				UpdatedAt:          now,
			},
			Recipe:        composition,
			Granulometric: seed.Granulometric.toModel(),
			TestResults:   results,
		}

		if err := repo.CreateFullSample(ctx, req); err != nil {
			return fmt.Errorf("create sample: %w", err)
		}
		inserted++
	}

	fmt.Printf("✓ Seeded %d samples\n", inserted)
	return nil
}

// toModel вспомогательный метод конвертации
func (g GranulometricSeed) toModel() models.Granulometric {
	siev := 100.0
	if g.Sieve31500 == nil {
		g.Sieve31500 = &siev
	}
	if g.Sieve22400 == nil {
		g.Sieve22400 = g.Sieve31500
	}
	if g.Sieve16000 == nil {
		g.Sieve16000 = g.Sieve22400
	}
	if g.Sieve11200 == nil {
		g.Sieve11200 = g.Sieve16000
	}
	if g.Sieve8000 == nil {
		g.Sieve8000 = g.Sieve11200
	}
	if g.Sieve5600 == nil {
		g.Sieve5600 = g.Sieve8000
	}
	if g.Sieve4000 == nil {
		g.Sieve4000 = g.Sieve5600
	}
	if g.Sieve2000 == nil {
		g.Sieve2000 = g.Sieve4000
	}
	if g.Sieve0125 == nil {
		g.Sieve0125 = g.Sieve2000
	}
	if g.Sieve0063 == nil {
		g.Sieve0063 = g.Sieve0125
	}
	return models.Granulometric{
		Sieve31500: *g.Sieve31500,
		Sieve22400: *g.Sieve22400,
		Sieve16000: *g.Sieve16000,
		Sieve11200: *g.Sieve11200,
		Sieve8000:  *g.Sieve8000,
		Sieve5600:  *g.Sieve5600,
		Sieve4000:  *g.Sieve4000,
		Sieve2000:  *g.Sieve2000,
		Sieve0125:  *g.Sieve0125,
		Sieve0063:  *g.Sieve0063,
	}
}

// ============ Seed-структуры ============

type SampleSeed struct {
	Name               string `json:"name"`
	Type               string `json:"type"`
	IsValidForTraining int64  `json:"is_valid_for_training"`
}

type RecipeSeed struct {
	IngredientName string   `json:"ingredient_name"`
	Density        *float64 `json:"density"`
	CategoryName   string   `json:"category_name"`
	ContentPct     float64  `json:"content_pct"`
}

type GranulometricSeed struct {
	Sieve31500 *float64 `json:"sieve_31500"` // 31.5 мм
	Sieve22400 *float64 `json:"sieve_22400"` // 22.4 мм
	Sieve16000 *float64 `json:"sieve_16000"` // 16.0 мм
	Sieve11200 *float64 `json:"sieve_11200"` // 11.2 мм
	Sieve8000  *float64 `json:"sieve_8000"`  // 8.0 мм
	Sieve5600  *float64 `json:"sieve_5600"`  // 5.6 мм
	Sieve4000  *float64 `json:"sieve_4000"`  // 4.0 мм
	Sieve2000  *float64 `json:"sieve_2000"`  // 2.0 мм
	Sieve0125  *float64 `json:"sieve_0125"`  // 0.125 мм
	Sieve0063  *float64 `json:"sieve_0063"`  // 0.063 мм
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
