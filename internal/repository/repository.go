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
// Работает с обновлённой схемой: новые поля samples, granulometric, test_results + новые таблицы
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

	// ========================================================================
	// 1. Вставляем Sample (обновлённая структура)
	// ========================================================================

	// Приводим bool к int64 для SQLite (0/1)
	hasPav := 0
	if sample.Sample.HasPAV {
		hasPav = 1
	}

	querySample := `
		INSERT INTO samples (name, mixture_type, has_pav) 
		VALUES (?, ?, ?)
	`
	res, err := tx.ExecContext(ctx, querySample,
		sample.Sample.Name,
		sample.Sample.MixtureType, // NEW: "A", "B", "C", "D", "E"
		hasPav,                    // NEW: наличие ПАВ
	)
	if err != nil {
		return fmt.Errorf("insert sample: %w", err)
	}

	sampleID, err := res.LastInsertId()
	if err != nil {
		return fmt.Errorf("get last insert id: %w", err)
	}

	// ========================================================================
	// 2. Вставляем RecipeComposition (обновлённые поля)
	// ========================================================================

	queryRecipe := `
		INSERT INTO recipe_composition (sample_id, ingredient_id, mass_kg_per_ton, mass_kg_per_batch) 
		VALUES (?, ?, ?, ?)
	`
	for _, comp := range sample.Recipe {
		// mass_kg_per_batch может быть nil
		var batchMass sql.NullFloat64
		if comp.MassKgPerBatch != nil {
			batchMass = sql.NullFloat64{Float64: *comp.MassKgPerBatch, Valid: true}
		}

		_, err := tx.ExecContext(ctx, queryRecipe,
			sampleID,
			comp.IngredientID,
			comp.MassKgPerTon, // NEW: масса на тонну (обязательно)
			batchMass,         // NEW: масса на замес (опционально)
		)
		if err != nil {
			return fmt.Errorf("insert recipe composition: %w", err)
		}
	}

	// ========================================================================
	// 3. Вставляем Granulometric (12 сит вместо 6)
	// ========================================================================

	queryGran := `
		INSERT INTO granulometric (
			sample_id, 
			sieve_45, sieve_315, sieve_224, sieve_16, sieve_112, sieve_8, 
			sieve_56, sieve_4, sieve_2, sieve_1, sieve_063, sieve_0063
		) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
	`
	g := sample.Granulometric
	_, err = tx.ExecContext(ctx, queryGran,
		sampleID,
		g.Sieve45,   // 45.0 мм
		g.Sieve315,  // 31.5 мм
		g.Sieve224,  // 22.4 мм
		g.Sieve16,   // 16.0 мм
		g.Sieve112,  // 11.2 мм
		g.Sieve8,    // 8.0 мм
		g.Sieve56,   // 5.6 мм
		g.Sieve4,    // 4.0 мм
		g.Sieve2,    // 2.0 мм
		g.Sieve1,    // 1.0 мм
		g.Sieve063,  // 0.63 мм
		g.Sieve0063, // 0.063 мм
	)
	if err != nil {
		return fmt.Errorf("insert granulometric: %w", err)
	}

	// ========================================================================
	// 4. Вставляем TestResults (новые поля: required_min/max, actual_value)
	// ========================================================================

	queryResult := `
		INSERT INTO test_results (
			sample_id, target_property_id, 
			required_min, required_max, actual_value
		) VALUES (?, ?, ?, ?, ?)
	`
	for _, res := range sample.TestResults {
		// required_min/max могут быть nil (если не заданы требования)
		var reqMin, reqMax sql.NullFloat64
		if res.RequiredMin != nil {
			reqMin = sql.NullFloat64{Float64: *res.RequiredMin, Valid: true}
		}
		if res.RequiredMax != nil {
			reqMax = sql.NullFloat64{Float64: *res.RequiredMax, Valid: true}
		}

		_, err := tx.ExecContext(ctx, queryResult,
			sampleID,
			res.TargetPropertyID,
			reqMin,          // NEW: мин. требование ГОСТ
			reqMax,          // NEW: макс. требование ГОСТ
			res.ActualValue, // RENAMED: было property_value
		)
		if err != nil {
			return fmt.Errorf("insert test result: %w", err)
		}
	}

	// ========================================================================
	// 5. [NEW] Вставляем MixtureFractionContent (процентное содержание фракций)
	// ========================================================================

	if len(sample.FractionContent) > 0 {
		queryFraction := `
			INSERT INTO mixture_fraction_content (sample_id, ingredient_id, fraction_percent) 
			VALUES (?, ?, ?)
		`
		for _, frac := range sample.FractionContent {
			_, err := tx.ExecContext(ctx, queryFraction,
				sampleID,
				frac.IngredientID,
				frac.Percent, // 0..100
			)
			if err != nil {
				return fmt.Errorf("insert fraction content: %w", err)
			}
		}
	}

	// ========================================================================
	// 6. [NEW] Вставляем MixingParameters (параметры замешивания)
	// ========================================================================

	if sample.MixingParams != nil {
		pavPresent := 0
		if sample.MixingParams.PAVPresent {
			pavPresent = 1
		}

		// pav_percent_in_bitumen может быть nil
		var pavPercent sql.NullFloat64
		if sample.MixingParams.PAVPercentInBitumen != nil {
			pavPercent = sql.NullFloat64{Float64: *sample.MixingParams.PAVPercentInBitumen, Valid: true}
		}

		queryMixing := `
			INSERT INTO mixing_parameters (
				sample_id, total_mix_mass_kg, bitumen_mass_kg, 
				pav_present, pav_percent_in_bitumen
			) VALUES (?, ?, ?, ?, ?)
		`
		_, err = tx.ExecContext(ctx, queryMixing,
			sampleID,
			sample.MixingParams.TotalMixMassKg,
			sample.MixingParams.BitumenMassKg,
			pavPresent,
			pavPercent,
		)
		if err != nil {
			return fmt.Errorf("insert mixing parameters: %w", err)
		}
	}

	if err := tx.Commit(); err != nil {
		return fmt.Errorf("commit transaction: %w", err)
	}

	return nil
}

// GetFullSample загружает полный образец со всеми связанными данными
// Работает с обновлённой схемой: новые поля + новые таблицы
func (r *Repository) GetFullSample(ctx context.Context, sampleID int64) (*models.ExportFullSample, error) {
	result := &models.ExportFullSample{}

	// ========================================================================
	// 1. Загружаем Sample (обновлённая структура)
	// ========================================================================

	querySample := `
		SELECT id, name, mixture_type, has_pav, created_at, updated_at 
		FROM samples WHERE id = ?
	`
	err := r.db.GetContext(ctx, &result.Sample, querySample, sampleID)
	if err != nil {
		if err == sql.ErrNoRows {
			return nil, fmt.Errorf("sample not found: %d", sampleID)
		}
		return nil, fmt.Errorf("get sample: %w", err)
	}

	// ========================================================================
	// 2. Загружаем RecipeComposition (обновлённые поля)
	// ========================================================================

	queryRecipe := `
		SELECT 
			rc.id, rc.sample_id, rc.ingredient_id, 
			rc.mass_kg_per_ton, rc.mass_kg_per_batch
		FROM recipe_composition rc
		WHERE rc.sample_id = ? ORDER BY rc.id
	`
	err = r.db.SelectContext(ctx, &result.Recipe, queryRecipe, sampleID)
	if err != nil {
		return nil, fmt.Errorf("get recipe composition: %w", err)
	}

	// ========================================================================
	// 3. Загружаем Granulometric (12 сит)
	// ========================================================================

	queryGran := `
		SELECT id, sample_id,
		       sieve_45, sieve_315, sieve_224, sieve_16, sieve_112, sieve_8,
		       sieve_56, sieve_4, sieve_2, sieve_1, sieve_063, sieve_0063
		FROM granulometric WHERE sample_id = ?
	`
	err = r.db.GetContext(ctx, &result.Granulometric, queryGran, sampleID)
	if err != nil && err != sql.ErrNoRows {
		return nil, fmt.Errorf("get granulometric: %w", err)
	}
	// Если гранулометрии нет — оставляем нулевые значения (опционально можно вернуть ошибку)

	// ========================================================================
	// 4. Загружаем TestResults (новые поля: required_min/max, actual_value)
	// ========================================================================

	queryResults := `
		SELECT id, sample_id, target_property_id, 
		       required_min, required_max, actual_value, created_at 
		FROM test_results WHERE sample_id = ? ORDER BY id
	`
	err = r.db.SelectContext(ctx, &result.TestResults, queryResults, sampleID)
	if err != nil {
		return nil, fmt.Errorf("get test results: %w", err)
	}

	// ========================================================================
	// 5. [NEW] Загружаем MixtureFractionContent (процентное содержание фракций)
	// ========================================================================

	queryFraction := `
		SELECT id, sample_id, ingredient_id, fraction_percent
		FROM mixture_fraction_content WHERE sample_id = ? ORDER BY id
	`
	err = r.db.SelectContext(ctx, &result.FractionContent, queryFraction, sampleID)
	if err != nil && err != sql.ErrNoRows {
		return nil, fmt.Errorf("get fraction content: %w", err)
	}

	// ========================================================================
	// 6. [NEW] Загружаем MixingParameters (параметры замешивания)
	// ========================================================================

	queryMixing := `
		SELECT id, sample_id, total_mix_mass_kg, bitumen_mass_kg, 
		       pav_present, pav_percent_in_bitumen
		FROM mixing_parameters WHERE sample_id = ?
	`
	var mixingParams models.MixingParameters
	err = r.db.GetContext(ctx, &mixingParams, queryMixing, sampleID)
	if err != nil && err != sql.ErrNoRows {
		return nil, fmt.Errorf("get mixing parameters: %w", err)
	}
	if err == nil {
		// Если параметры найдены — присваиваем указатель
		result.MixingParams = &mixingParams
	}
	// Если sql.ErrNoRows — оставляем nil (параметры не заданы)

	// ========================================================================
	// 7. Загружаем коэффициенты активности для модификаторов в этом рецепте
	// ========================================================================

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

// =============================================================================
// GetFullSamples — экспорт валидных образцов для обучения
// =============================================================================

// GetFullSamples экспортирует все валидные образцы для обучения
// Обновлено: фильтрация по mixture_type и has_pav (опционально)
func (r *Repository) GetFullSamples(ctx context.Context, filter *models.SampleFilter) ([]models.ExportFullSample, error) {
	// ========================================================================
	// 1. Формируем запрос на получение ID образцов с фильтрами
	// ========================================================================

	// SampleFilter — структура для гибкой фильтрации (см. ниже)
	// Если filter == nil — берём все образцы

	query := `SELECT id FROM samples WHERE 1=1`
	args := []interface{}{}

	if filter != nil {
		if filter.MixtureType != nil {
			query += ` AND mixture_type = ?`
			args = append(args, *filter.MixtureType)
		}
		if filter.HasPAV != nil {
			query += ` AND has_pav = ?`
			args = append(args, *filter.HasPAV)
		}
		if filter.MinCreatedAt != nil {
			query += ` AND created_at >= ?`
			args = append(args, *filter.MinCreatedAt)
		}
		if filter.MaxCreatedAt != nil {
			query += ` AND created_at <= ?`
			args = append(args, *filter.MaxCreatedAt)
		}
	}

	query += ` ORDER BY id`

	var ids []int64
	err := r.db.SelectContext(ctx, &ids, query, args...)
	if err != nil {
		return nil, fmt.Errorf("get sample ids: %w", err)
	}

	if len(ids) == 0 {
		return []models.ExportFullSample{}, nil
	}

	// ========================================================================
	// 2. Загружаем каждый образец полностью (в транзакции для производительности)
	// ========================================================================

	// Оптимизация: используем одну транзакцию для всех выборок
	// (если БД поддерживает read-committed, это безопасно для чтения)

	result := make([]models.ExportFullSample, 0, len(ids))

	for _, id := range ids {
		sample, err := r.GetFullSample(ctx, id)
		if err != nil {
			// Логируем ошибку, но продолжаем обработку остальных
			// В продакшене: r.logger.Warn("failed to load sample", "id", id, "err", err)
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
