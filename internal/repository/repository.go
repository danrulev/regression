package repository

import (
	"context"
	"database/sql"
	"fmt"
	"regression/internal/models"
	"time"

	"github.com/jmoiron/sqlx"
)

type Repository struct {
	db *sqlx.DB
}

func NewRepository(db *sqlx.DB) *Repository {
	return &Repository{db: db}
}

// CreateFullSample создает образец со всеми связанными данными в транзакции
func (r *Repository) CreateFullSample(ctx context.Context, sample models.CreateFullSample) error {
	tx, err := r.db.BeginTxx(ctx, nil)
	if err != nil {
		return fmt.Errorf("begin transaction: %w", err)
	}
	defer func() {
		if p := recover(); p != nil {
			_ = tx.Rollback()
			panic(p)
		} else if err != nil {
			_ = tx.Rollback()
		}
	}()

	// 1. Вставляем Sample
	isValid := 0
	if sample.Sample.IsValidForTraining {
		isValid = 1
	}

	querySample := `
		INSERT INTO samples (name, is_valid_for_training, created_at, updated_at) 
		VALUES (?, ?, ?, ?)
	`
	res, err := tx.ExecContext(ctx, querySample,
		sample.Sample.Name,
		isValid,
		sample.Sample.CreatedAt,
		sample.Sample.UpdatedAt,
	)
	if err != nil {
		return fmt.Errorf("insert sample: %w", err)
	}

	sampleID, err := res.LastInsertId()
	if err != nil {
		return fmt.Errorf("get last insert id: %w", err)
	}

	// 2. Вставляем RecipeComposition
	queryRecipe := `
		INSERT INTO recipe_composition (sample_id, ingredient_id, density, mass_kg) 
		VALUES (?, ?, ?, ?)
	`
	for _, comp := range sample.Recipe {
		_, err := tx.ExecContext(ctx, queryRecipe,
			sampleID,
			comp.IngredientID,
			comp.Density,
			comp.MassKg,
		)
		if err != nil {
			return fmt.Errorf("insert recipe composition: %w", err)
		}
	}

	// 3. Вставляем Granulometric (ОБНОВЛЕНО: 10 сит по ГОСТ Р 58406)
	queryGran := `
		INSERT INTO granulometric (
			sample_id, 
			sieve_31500, sieve_22400, sieve_16000, sieve_11200, 
			sieve_8000, sieve_5600, sieve_4000, sieve_2000, 
			sieve_0125, sieve_0063
		) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
	`
	g := sample.Granulometric
	_, err = tx.ExecContext(ctx, queryGran,
		sampleID,
		g.Sieve31500, g.Sieve22400, g.Sieve16000, g.Sieve11200,
		g.Sieve8000, g.Sieve5600, g.Sieve4000, g.Sieve2000,
		g.Sieve0125, g.Sieve0063,
	)
	if err != nil {
		return fmt.Errorf("insert granulometric: %w", err)
	}

	// 4. Вставляем TestResults
	queryResult := `
		INSERT INTO test_results (sample_id, target_property_id, property_value, created_at) 
		VALUES (?, ?, ?, ?)
	`
	for _, res := range sample.TestResults {
		_, err := tx.ExecContext(ctx, queryResult,
			sampleID,
			res.TargetPropertyID,
			res.PropertyValue,
			res.CreatedAt,
		)
		if err != nil {
			return fmt.Errorf("insert test result: %w", err)
		}
	}

	if err := tx.Commit(); err != nil {
		return fmt.Errorf("commit transaction: %w", err)
	}

	return nil
}

// GetFullSample загружает полный образец со всеми связанными данными
func (r *Repository) GetFullSample(ctx context.Context, sampleID int64) (*models.ExportFullSample, error) {
	result := &models.ExportFullSample{}

	// 1. Загружаем Sample
	querySample := `SELECT id, name, is_valid_for_training, created_at, updated_at FROM samples WHERE id = ?`
	err := r.db.GetContext(ctx, &result.Sample, querySample, sampleID)
	if err != nil {
		if err == sql.ErrNoRows {
			return nil, fmt.Errorf("sample not found: %d", sampleID)
		}
		return nil, fmt.Errorf("get sample: %w", err)
	}

	// 2. Загружаем RecipeComposition (с JOIN для получения category_id)
	queryRecipe := `
		SELECT 
			rc.id, rc.sample_id, rc.ingredient_id, i.category_id,
			rc.density, rc.mass_kg 
		FROM recipe_composition rc
		JOIN ingredients i ON rc.ingredient_id = i.id
		WHERE rc.sample_id = ? ORDER BY rc.id
	`
	err = r.db.SelectContext(ctx, &result.Recipe, queryRecipe, sampleID)
	if err != nil {
		return nil, fmt.Errorf("get recipe composition: %w", err)
	}

	// 3. Загружаем Granulometric (ОБНОВЛЕНО: 10 сит по ГОСТ Р 58406)
	queryGran := `
		SELECT id, sample_id, 
		       sieve_31500, sieve_22400, sieve_16000, sieve_11200,
		       sieve_8000, sieve_5600, sieve_4000, sieve_2000,
		       sieve_0125, sieve_0063
		FROM granulometric WHERE sample_id = ?
	`
	err = r.db.GetContext(ctx, &result.Granulometric, queryGran, sampleID)
	if err != nil && err != sql.ErrNoRows {
		return nil, fmt.Errorf("get granulometric: %w", err)
	}

	// 4. Загружаем TestResults
	queryResults := `
		SELECT id, sample_id, target_property_id, property_value, created_at 
		FROM test_results WHERE sample_id = ? ORDER BY id
	`
	err = r.db.SelectContext(ctx, &result.TestResults, queryResults, sampleID)
	if err != nil {
		return nil, fmt.Errorf("get test results: %w", err)
	}

	return result, nil
}

// GetGranulometric возвращает гранулометрический состав для образца
func (r *Repository) GetGranulometric(ctx context.Context, sampleID int64) (*models.Granulometric, error) {
	// ОБНОВЛЕНО: 10 сит по ГОСТ Р 58406
	query := `
		SELECT id, sample_id, 
		       sieve_31500, sieve_22400, sieve_16000, sieve_11200,
		       sieve_8000, sieve_5600, sieve_4000, sieve_2000,
		       sieve_0125, sieve_0063
		FROM granulometric 
		WHERE sample_id = ?
	`
	var granulometric models.Granulometric
	err := r.db.GetContext(ctx, &granulometric, query, sampleID)
	if err != nil {
		if err == sql.ErrNoRows {
			return nil, fmt.Errorf("granulometric not found for sample: %d", sampleID)
		}
		return nil, fmt.Errorf("get granulometric: %w", err)
	}
	return &granulometric, nil
}

// GetFullSamples экспортирует все валидные образцы для обучения
func (r *Repository) GetFullSamples(ctx context.Context) ([]models.ExportFullSample, error) {
	queryIDs := `SELECT id FROM samples WHERE is_valid_for_training = 1 ORDER BY id`
	var ids []int64
	err := r.db.SelectContext(ctx, &ids, queryIDs)
	if err != nil {
		return nil, fmt.Errorf("get sample ids: %w", err)
	}

	if len(ids) == 0 {
		return []models.ExportFullSample{}, nil
	}

	result := make([]models.ExportFullSample, 0, len(ids))
	for _, id := range ids {
		sample, err := r.GetFullSample(ctx, id)
		if err != nil {
			continue
		}
		result = append(result, *sample)
	}

	return result, nil
}

// GetIngredients возвращает все ингредиенты
func (r *Repository) GetIngredients(ctx context.Context) ([]models.Ingredient, error) {
	query := `SELECT id, name, density, category_id, created_at, updated_at FROM ingredients ORDER BY name`
	var ingredients []models.Ingredient
	err := r.db.SelectContext(ctx, &ingredients, query)
	if err != nil {
		return nil, fmt.Errorf("get ingredients: %w", err)
	}
	return ingredients, nil
}

// GetIngredientsByCategory возвращает ингредиенты по категории
func (r *Repository) GetIngredientsByCategory(ctx context.Context, categoryID int64) ([]models.Ingredient, error) {
	query := `
		SELECT id, name, density, category_id, created_at, updated_at 
		FROM ingredients 
		WHERE category_id = ? ORDER BY name
	`
	var ingredients []models.Ingredient
	err := r.db.SelectContext(ctx, &ingredients, query, categoryID)
	if err != nil {
		return nil, fmt.Errorf("get ingredients by category: %w", err)
	}
	return ingredients, nil
}

// GetIngredient возвращает ингредиент по ID
func (r *Repository) GetIngredient(ctx context.Context, ingredientID int64) (*models.Ingredient, error) {
	query := `SELECT id, name, density, category_id, created_at, updated_at FROM ingredients WHERE id = ?`
	var ingredient models.Ingredient
	err := r.db.GetContext(ctx, &ingredient, query, ingredientID)
	if err != nil {
		if err == sql.ErrNoRows {
			return nil, fmt.Errorf("ingredient not found: %d", ingredientID)
		}
		return nil, fmt.Errorf("get ingredient: %w", err)
	}
	return &ingredient, nil
}

func (r *Repository) CreateOrGetIngredient(ctx context.Context, name string, categoryName string, density float64) (*models.Ingredient, error) {
	// 1. Пытаемся найти существующий (регистронезависимый поиск)
	var ing models.Ingredient
	query := `SELECT id, name, density, category_id, created_at, updated_at FROM ingredients WHERE LOWER(name) = LOWER(?)`
	err := r.db.GetContext(ctx, &ing, query, name)

	if err == nil {
		return &ing, nil // Найден, возвращаем
	}

	if err != sql.ErrNoRows {
		return nil, fmt.Errorf("search ingredient %s: %w", name, err)
	}

	// 2. Не найден (sql.ErrNoRows) — создаем новый
	// Сначала получаем ID категории по её строковому имени
	var category models.Category
	queryCat := `SELECT id, name FROM categories WHERE name = ?`
	err = r.db.GetContext(ctx, &category, queryCat, categoryName)
	if err != nil {
		if err == sql.ErrNoRows {
			return nil, fmt.Errorf("category '%s' not found in DB (check categories table)", categoryName)
		}
		return nil, fmt.Errorf("get category %s: %w", categoryName, err)
	}

	// Формируем объект для создания
	newIng := models.Ingredient{
		Name:       name,
		Density:    density,
		CategoryID: category.ID,
	}

	// Создаем через существующий метод
	id, err := r.CreateIngredient(ctx, newIng)
	if err != nil {
		return nil, fmt.Errorf("create ingredient %s: %w", name, err)
	}

	newIng.ID = id
	return &newIng, nil
}

// GetCategories возвращает все категории
func (r *Repository) GetCategories(ctx context.Context) ([]models.Category, error) {
	query := `SELECT id, name FROM categories ORDER BY name`
	var categories []models.Category
	err := r.db.SelectContext(ctx, &categories, query)
	if err != nil {
		return nil, fmt.Errorf("get categories: %w", err)
	}
	return categories, nil
}

// GetTargetProperties возвращает все целевые свойства (7 новых параметров)
func (r *Repository) GetTargetProperties(ctx context.Context) ([]models.TargetProperty, error) {
	query := `SELECT id, name, unit, min_value, max_value, description FROM target_properties ORDER BY id`
	var properties []models.TargetProperty
	err := r.db.SelectContext(ctx, &properties, query)
	if err != nil {
		return nil, fmt.Errorf("get target properties: %w", err)
	}
	return properties, nil
}

func (r *Repository) GetTargetPropertyByName(ctx context.Context, name string) (*models.TargetProperty, error) {
	query := `SELECT id, name, unit, min_value, max_value, description FROM target_properties WHERE name = ?`
	var property models.TargetProperty
	err := r.db.GetContext(ctx, &property, query, name)
	if err != nil {
		return nil, fmt.Errorf("get target property by name: %w", err)
	}
	return &property, nil
}

// GetReceipeComposition возвращает состав рецепта для образца
func (r *Repository) GetReceipeComposition(ctx context.Context, sampleID int64) ([]models.RecipeComposition, error) {
	query := `
		SELECT 
			rc.id, rc.sample_id, rc.ingredient_id, i.category_id,
			rc.density, rc.mass_kg 
		FROM recipe_composition rc
		JOIN ingredients i ON rc.ingredient_id = i.id
		WHERE rc.sample_id = ? ORDER BY rc.id
	`
	var composition []models.RecipeComposition
	err := r.db.SelectContext(ctx, &composition, query, sampleID)
	if err != nil {
		return nil, fmt.Errorf("get recipe composition: %w", err)
	}
	return composition, nil
}

// GetTestResults возвращает результаты испытаний для образца
func (r *Repository) GetTestResults(ctx context.Context, sampleID int64) ([]models.TestResult, error) {
	query := `
		SELECT id, sample_id, target_property_id, property_value, created_at 
		FROM test_results 
		WHERE sample_id = ? ORDER BY target_property_id
	`
	var results []models.TestResult
	err := r.db.SelectContext(ctx, &results, query, sampleID)
	if err != nil {
		return nil, fmt.Errorf("get test results: %w", err)
	}
	return results, nil
}

func (r Repository) CreateIngredient(ctx context.Context, ingredient models.Ingredient) (int64, error) {
	query := `
		INSERT INTO ingredients (name, density, category_id, created_at, updated_at) VALUES (?, ?, ?, ?, ?)
	`
	res, err := r.db.ExecContext(ctx, query, ingredient.Name, ingredient.Density, ingredient.CategoryID, time.Now().Unix(), time.Now().Unix())
	if err != nil {
		return 0, fmt.Errorf("create ingredient: %w", err)
	}

	id, err := res.LastInsertId()
	if err != nil {
		return 0, fmt.Errorf("get last insert id: %w", err)
	}

	return id, nil
}
