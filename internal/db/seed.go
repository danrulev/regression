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
	if err := seedIngredients(ctx, dataDir, repo); err != nil {
		return fmt.Errorf("seed ingredients: %w", err)
	}
	if err := seedFullSamples(ctx, dataDir, repo); err != nil {
		return fmt.Errorf("seed samples: %w", err)
	}

	fmt.Println("✓ Database seeded successfully")
	return nil
}

// seedIngredients загружает ингредиенты из JSON
func seedIngredients(ctx context.Context, dataDir string, repo *repository.Repository) error {
	file := filepath.Join(dataDir, "ingredients.json")
	data, err := os.ReadFile(file)
	if err != nil {
		return fmt.Errorf("read file: %w", err)
	}

	var seeds []models.Ingredient
	if err := json.Unmarshal(data, &seeds); err != nil {
		return fmt.Errorf("parse JSON: %w", err)
	}

	now := time.Now().Unix()
	inserted := 0

	for _, ing := range seeds {
		// Пропускаем если уже есть (по имени)
		existing, err := repo.GetIngredientByName(ctx, ing.Name)
		if err == nil && existing != nil {
			continue // уже существует
		}

		ing.CreatedAt = now
		ing.UpdatedAt = now

		_, err = repo.CreateIngredient(ctx, ing)
		if err != nil {
			return fmt.Errorf("create ingredient %s: %w", ing.Name, err)
		}
		inserted++
	}

	fmt.Printf("✓ Seeded %d ingredients\n", inserted)
	return nil
}

// seedFullSamples загружает образцы с рецептами и результатами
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
			ing, err := repo.GetIngredientByName(ctx, comp.IngredientName)
			if err != nil {
				return fmt.Errorf("find ingredient %s: %w", comp.IngredientName, err)
			}
			composition = append(composition, models.RecipeComposition{
				IngredientID: ing.ID,
				Density:      comp.Density,
				Content:      comp.Content,
				// SampleID проставится в репозитории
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
	Content        float64  `json:"content"`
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
