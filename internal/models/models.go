package models

// Category соответствует таблице categories
type Category struct {
	ID   int64  `db:"id" json:"id"`
	Name string `db:"name" json:"name"` // CHECK: IN ('aggregate', 'binder', 'filler', 'modifier', 'water')
}

// Ingredient соответствует таблице ingredients
type Ingredient struct {
	ID         int64    `db:"id" json:"id"`
	Name       string   `db:"name" json:"name"`
	Density    *float64 `db:"density" json:"density"`
	CategoryID int64    `db:"category_id" json:"category_id"`
	CreatedAt  int64    `db:"created_at" json:"created_at"` // Unix timestamp
	UpdatedAt  int64    `db:"updated_at" json:"updated_at"` // Unix timestamp
}

// TargetProperty соответствует таблице target_properties
type TargetProperty struct {
	ID       int64   `db:"id" json:"id"`
	Name     string  `db:"name" json:"name"` // CHECK: IN ('strength', 'density', 'water_resistance')
	Unit     string  `db:"unit" json:"unit"`
	MinValue float64 `db:"min_value" json:"min_value"`
	MaxValue float64 `db:"max_value" json:"max_value"`
}

// IngredientActivityCoefficient соответствует таблице ingredient_activity_coefficients
type IngredientActivityCoefficient struct {
	ID               int64   `db:"id" json:"id"`
	IngredientID     int64   `db:"ingredient_id" json:"ingredient_id"`
	TargetPropertyID int64   `db:"target_property_id" json:"target_property_id"`
	ActivityCoef     float64 `db:"activity_coef" json:"activity_coef"`
}

// Sample соответствует таблице samples
type Sample struct {
	ID                 int64  `db:"id" json:"id"`
	Name               string `db:"name" json:"name"`
	IsValidForTraining bool   `db:"is_valid_for_training" json:"is_valid_for_training"` // 0 или 1
	CreatedAt          int64  `db:"created_at" json:"created_at"`                       // Unix timestamp
	UpdatedAt          int64  `db:"updated_at" json:"updated_at"`                       // Unix timestamp
}

// RecipeComposition соответствует таблице recipe_composition
type RecipeComposition struct {
	ID           int64    `db:"id" json:"id"`
	SampleID     int64    `db:"sample_id" json:"sample_id"`
	IngredientID int64    `db:"ingredient_id" json:"ingredient_id"`
	CategoryID   int64    `db:"category_id" json:"category_id"`
	Density      *float64 `db:"density" json:"density"` // Nullable (NULL если не указано)
	MassKg       float64  `db:"mass_kg" json:"mass_kg"` // CHECK >= 0
	// Процентное содержание (заполняется при чтении)
	PercentByMineralPart float64 `json:"percent_by_mineral_part,omitempty"` // % от минеральной части (для битума)
	PercentByTotalBase   float64 `json:"percent_by_total_base,omitempty"`   // % от (минеральная + битум) для добавок
}

// Granulometric соответствует таблице granulometric
type Granulometric struct {
	ID         int64   `db:"id" json:"id"`
	SampleID   int64   `db:"sample_id" json:"sample_id"`
	Sieve0071  float64 `db:"sieve_0071" json:"sieve_0071"`   // 0.071 мм
	Sieve0315  float64 `db:"sieve_0315" json:"sieve_0315"`   // 0.315 мм
	Sieve0630  float64 `db:"sieve_0630" json:"sieve_0630"`   // 0.63 мм
	Sieve2500  float64 `db:"sieve_2500" json:"sieve_2500"`   // 2.5 мм
	Sieve5000  float64 `db:"sieve_5000" json:"sieve_5000"`   // 5.0 мм
	Sieve10000 float64 `db:"sieve_10000" json:"sieve_10000"` // 10.0 мм
}

// TestResult соответствует таблице test_results
type TestResult struct {
	ID               int64   `db:"id" json:"id"`
	SampleID         int64   `db:"sample_id" json:"sample_id"`
	TargetPropertyID int64   `db:"target_property_id" json:"target_property_id"`
	PropertyValue    float64 `db:"property_value" json:"property_value"`
	CreatedAt        int64   `db:"created_at" json:"created_at"` // Unix timestamp
}

type CreateFullSample struct {
	Sample        Sample              `json:"sample"`
	Recipe        []RecipeComposition `json:"recipe"`
	Granulometric Granulometric       `json:"granulometric"`
	TestResults   []TestResult        `json:"test_results"`
}

type ExportFullSample struct {
	Sample        Sample                          `json:"sample"`
	Recipe        []RecipeComposition             `json:"recipe"`
	Granulometric Granulometric                   `json:"granulometric"`
	TestResults   []TestResult                    `json:"test_results"`
	Coefficients  []IngredientActivityCoefficient `json:"coefficients"`
}

type PredictRequest struct {
	Recipe        []RecipeRequest `json:"recipe"`
	Granulometric Granulometric   `json:"granulometric"`
}

// RecipeRequest запрос на добавление ингредиента в рецепт
type RecipeRequest struct {
	IngredientID int64    `db:"ingredient_id" json:"ingredient_id"`
	Density      *float64 `db:"density" json:"density"` // Nullable (NULL если не указано)
	MassKg       float64  `db:"mass_kg" json:"mass_kg"` // CHECK >= 0
	// При создании можно указать проценты вместо массы (опционально)
	PercentByMineralPart *float64 `json:"percent_by_mineral_part,omitempty"` // % от минеральной части
	PercentByTotalBase   *float64 `json:"percent_by_total_base,omitempty"`   // % от (минеральная + битум)
}

type FlatSampleData struct {
	SampleID int64              `json:"sample_id"`
	Features map[string]float64 `json:"features"` // Признаки
	Targets  map[string]float64 `json:"targets"`  // Целевые переменные
}
