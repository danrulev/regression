package repository

import (
	"context"
	"database/sql"
	"fmt"
	"regression/internal/models"
	"strings"
	"time"

	"github.com/jmoiron/sqlx"
	"go.uber.org/zap"
)

type Repository struct {
	db  *sqlx.DB
	log *zap.Logger
}

func NewRepository(db *sqlx.DB, log *zap.Logger) *Repository {
	return &Repository{db: db, log: log}
}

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

	// 1. Insert Sample
	querySample := `
		INSERT INTO samples (name, type, is_valid_for_training, created_at, updated_at) 
		VALUES (?, ?, ?, ?, ?)
	`
	res, err := tx.ExecContext(ctx, querySample,
		sample.Sample.Name,
		sample.Sample.Type,
		boolToInt(sample.Sample.IsValidForTraining), // Helper function needed or cast manually
		sample.Sample.CreatedAt,
		sample.Sample.UpdatedAt,
	)
	if err != nil {
		return fmt.Errorf("insert sample: %w, %s", err, sample.Sample.Name)
	}

	sampleID, err := res.LastInsertId()
	if err != nil {
		return fmt.Errorf("get last insert id: %w", err)
	}

	// 2. Insert RecipeComposition
	queryRecipe := `
		INSERT INTO recipe_composition (sample_id, ingredient_id, density, content_pct) 
		VALUES (?, ?, ?, ?)
	`
	for _, comp := range sample.Recipe {
		_, err := tx.ExecContext(ctx, queryRecipe,
			sampleID,
			comp.IngredientID,
			comp.Density,
			comp.ContentPct,
		)
		if err != nil {
			return fmt.Errorf("insert recipe composition for ingredient %d: %w", comp.IngredientID, err)
		}
	}

	// 3. Insert Granulometric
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

	// 4. Insert TestResults
	queryResult := `
		INSERT INTO test_results (sample_id, target_property_id, property_value, created_at) 
		VALUES (?, ?, ?, ?)
	`
	for _, resItem := range sample.TestResults {
		_, err := tx.ExecContext(ctx, queryResult,
			sampleID,
			resItem.TargetPropertyID,
			resItem.PropertyValue,
			resItem.CreatedAt,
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

// Helper to convert bool to int for SQLite
func boolToInt(b bool) int {
	if b {
		return 1
	}
	return 0
}

func (r *Repository) GetFullSample(ctx context.Context, sampleID int64) (*models.ExportFullSample, error) {
	result := &models.ExportFullSample{}

	// 1. Load Sample
	// FIX: Added 'type' to SELECT list to match models.Sample struct
	querySample := `SELECT id, name, type, is_valid_for_training, created_at, updated_at FROM samples WHERE id = ?`
	err := r.db.GetContext(ctx, &result.Sample, querySample, sampleID)
	if err != nil {
		if err == sql.ErrNoRows {
			return nil, fmt.Errorf("sample not found: %d", sampleID)
		}
		return nil, fmt.Errorf("get sample: %w", err)
	}

	// 2. Load RecipeComposition with JOIN
	// FIX: Selected i.name and i.category_id to populate fields in models.RecipeComposition
	queryRecipe := `
		SELECT 
			rc.id, 
			rc.sample_id, 
			rc.ingredient_id, 
			i.name as name, 
			i.category_id as category_id,
			rc.density, 
			rc.content_pct 
		FROM recipe_composition rc
		JOIN ingredients i ON rc.ingredient_id = i.id
		WHERE rc.sample_id = ? ORDER BY rc.id
	`
	err = r.db.SelectContext(ctx, &result.Recipe, queryRecipe, sampleID)
	if err != nil {
		return nil, fmt.Errorf("get recipe composition: %w", err)
	}

	// 3. Load Granulometric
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
	// If ErrNoRows, Granulometric will be empty struct, which is fine or you can handle it explicitly

	// 4. Load TestResults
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
			r.log.Warn("⚠️ Skipping sample due to error", zap.Int64("id", id), zap.Error(err))
			continue
		}
		result = append(result, *sample)
	}

	return result, nil
}

// ... остальные методы (GetIngredients и т.д.) остаются без изменений, они выглядят корректно ...
func (r *Repository) GetIngredients(ctx context.Context) ([]models.Ingredient, error) {
	query := `SELECT id, name, density, category_id, created_at, updated_at FROM ingredients ORDER BY name`
	var ingredients []models.Ingredient
	err := r.db.SelectContext(ctx, &ingredients, query)
	if err != nil {
		return nil, fmt.Errorf("get ingredients: %w", err)
	}
	return ingredients, nil
}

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

func (r *Repository) GetCategories(ctx context.Context) ([]models.Category, error) {
	query := `SELECT id, name FROM categories ORDER BY name`
	var categories []models.Category
	err := r.db.SelectContext(ctx, &categories, query)
	if err != nil {
		return nil, fmt.Errorf("get categories: %w", err)
	}
	return categories, nil
}

func (r *Repository) GetCategoryIDByName(ctx context.Context, name string) (int64, error) {
	query := `SELECT id FROM categories WHERE name = ?`
	var id int64
	err := r.db.GetContext(ctx, &id, query, name)
	if err != nil {
		return 0, fmt.Errorf("get category id by name: %w", err)
	}
	return id, nil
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

func (r *Repository) CreateIngredient(ctx context.Context, ingredient models.Ingredient) (int64, error) {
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

func (r *Repository) GetOrCreateIngredient(ctx context.Context, name string, density float64, categoryID int64) (int64, error) {
	var id int64
	err := r.db.QueryRowContext(ctx,
		"SELECT id FROM ingredients WHERE name = ?", name).Scan(&id)

	if err == nil {
		return id, nil
	}
	if err != sql.ErrNoRows {
		return 0, fmt.Errorf("query ingredient: %w", err)
	}

	result, err := r.db.ExecContext(ctx,
		`INSERT INTO ingredients (name, category_id, density, created_at, updated_at) 
		 VALUES (?, ?, ?, strftime('%s', 'now'), strftime('%s', 'now'))`,
		name, categoryID, density,
	)
	if err != nil {
		if strings.Contains(err.Error(), "UNIQUE constraint failed") || strings.Contains(err.Error(), "UNIQUE constraint") {
			err = r.db.QueryRowContext(ctx,
				"SELECT id FROM ingredients WHERE name = ?", name).Scan(&id)
			if err == nil {
				return id, nil
			}
		}
		return 0, fmt.Errorf("insert ingredient: %w", err)
	}

	ingredientID, err := result.LastInsertId()
	if err != nil {
		return 0, fmt.Errorf("get last insert id: %w", err)
	}

	return ingredientID, nil
}
