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
	// Приводим bool к int64 для SQLite (0/1)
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
			comp.Density, // sqlx обработает nil для *float64
			comp.MassKg,
		)
		if err != nil {
			return fmt.Errorf("insert recipe composition: %w", err)
		}
	}

	// 3. Вставляем Granulometric
	queryGran := `
		INSERT INTO granulometric (
			sample_id, sieve_0071, sieve_0315, sieve_0630, 
			sieve_2500, sieve_5000, sieve_10000
		) VALUES (?, ?, ?, ?, ?, ?, ?)
	`
	g := sample.Granulometric
	_, err = tx.ExecContext(ctx, queryGran,
		sampleID,
		g.Sieve0071, g.Sieve0315, g.Sieve0630,
		g.Sieve2500, g.Sieve5000, g.Sieve10000,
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
	querySample := `SELECT id, is_valid_for_training, created_at, updated_at FROM samples WHERE id = ?`
	err := r.db.GetContext(ctx, &result.Sample, querySample, sampleID)
	if err != nil {
		if err == sql.ErrNoRows {
			return nil, fmt.Errorf("sample not found: %d", sampleID)
		}
		return nil, fmt.Errorf("get sample: %w", err)
	}

	// 2. Загружаем RecipeComposition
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

	// 3. Загружаем Granulometric
	queryGran := `
		SELECT id, sample_id, sieve_0071, sieve_0315, sieve_0630, 
		       sieve_2500, sieve_5000, sieve_10000 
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

	// 5. Загружаем коэффициенты активности для модификаторов в этом рецепте
	// Собираем список ingredient_id из рецепта
	ingredientIDs := make([]int64, 0, len(result.Recipe))
	for _, comp := range result.Recipe {
		ingredientIDs = append(ingredientIDs, comp.IngredientID)
	}

	if len(ingredientIDs) > 0 {
		query, args, err := sqlx.In(`
			SELECT id, ingredient_id, target_property_id, activity_coef 
			FROM ingredient_activity_coefficients 
			WHERE ingredient_id IN (?)
		`, ingredientIDs)
		if err != nil {
			return nil, fmt.Errorf("build coefficients query: %w", err)
		}
		query = r.db.Rebind(query)

		err = r.db.SelectContext(ctx, &result.Coefficients, query, args...)
		if err != nil {
			return nil, fmt.Errorf("get activity coefficients: %w", err)
		}
	}

	return result, nil
}

// GetFullSamples экспортирует все валидные образцы для обучения (плоская структура)
func (r *Repository) GetFullSamples(ctx context.Context) ([]models.ExportFullSample, error) {
	// Получаем список ID валидных образцов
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
			// Логируем ошибку, но продолжаем обработку остальных
			// В продакшене здесь лучше использовать logger
			continue
		}
		result = append(result, *sample)
	}

	return result, nil
}

// GetIngredients возвращает все ингредиенты
func (r *Repository) GetIngredients(ctx context.Context) ([]models.Ingredient, error) {
	query := `SELECT id, name, category_id, created_at, updated_at FROM ingredients ORDER BY name`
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
		SELECT id, name, category_id, created_at, updated_at 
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

// GetIngredientByName возвращает ингредиент по имени (регистронезависимый поиск)
func (r *Repository) GetIngredientByName(ctx context.Context, ingredientName string) (*models.Ingredient, error) {
	query := `SELECT id, name, density, category_id, created_at, updated_at FROM ingredients WHERE LOWER(name) = LOWER(?)`
	var ingredient models.Ingredient
	err := r.db.GetContext(ctx, &ingredient, query, ingredientName)
	if err != nil {
		if err == sql.ErrNoRows {
			return nil, fmt.Errorf("ingredient not found: %s", ingredientName)
		}
		return nil, fmt.Errorf("get ingredient by name: %w", err)
	}
	return &ingredient, nil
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

// GetTargetProperties возвращает все целевые свойства
func (r *Repository) GetTargetProperties(ctx context.Context) ([]models.TargetProperty, error) {
	query := `SELECT id, name, unit, min_value, max_value FROM target_properties ORDER BY name`
	var properties []models.TargetProperty
	err := r.db.SelectContext(ctx, &properties, query)
	if err != nil {
		return nil, fmt.Errorf("get target properties: %w", err)
	}
	return properties, nil
}

func (r *Repository) GetTargetPropertyByName(ctx context.Context, name string) (*models.TargetProperty, error) {
	query := `SELECT id, name, unit, min_value, max_value FROM target_properties WHERE name = ?`

	var property models.TargetProperty
	err := r.db.GetContext(ctx, &property, query, name)
	if err != nil {
		return nil, fmt.Errorf("get target property by name: %w", err)
	}
	return &property, nil
}

// GetReceipeComposition возвращает состав рецепта для образца
// Примечание: намеренно сохранено название с опечаткой для совместимости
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

// GetGranulometric возвращает гранулометрический состав для образца
func (r *Repository) GetGranulometric(ctx context.Context, sampleID int64) (*models.Granulometric, error) {
	query := `
		SELECT id, sample_id, sieve_0071, sieve_0315, sieve_0630, 
		       sieve_2500, sieve_5000, sieve_10000 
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

// GetActivityCoefficient вспомогательный метод: получить коэффициент активности для ингредиента и свойства
func (r *Repository) GetActivityCoefficient(ctx context.Context, ingredientID, targetPropertyID int64) (float64, error) {
	query := `SELECT activity_coef FROM ingredient_activity_coefficients WHERE ingredient_id = ? AND target_property_id = ?`
	var coef float64
	err := r.db.GetContext(ctx, &coef, query, ingredientID, targetPropertyID)
	if err != nil {
		if err == sql.ErrNoRows {
			// Возвращаем дефолтное значение 1.0 если коэффициент не задан
			return 1.0, nil
		}
		return 0, fmt.Errorf("get activity coefficient: %w", err)
	}
	return coef, nil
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
		return 0, fmt.Errorf("create ingredient: %w", err)
	}

	return id, nil
}
