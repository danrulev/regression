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
	return models.Granulometric{
		Sieve0071:  g.Sieve0071,
		Sieve0315:  g.Sieve0315,
		Sieve0630:  g.Sieve0630,
		Sieve2500:  g.Sieve2500,
		Sieve5000:  g.Sieve5000,
		Sieve10000: g.Sieve10000,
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
	Sieve0071  float64 `json:"sieve_0071"`
	Sieve0315  float64 `json:"sieve_0315"`
	Sieve0630  float64 `json:"sieve_0630"`
	Sieve2500  float64 `json:"sieve_2500"`
	Sieve5000  float64 `json:"sieve_5000"`
	Sieve10000 float64 `json:"sieve_10000"`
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
