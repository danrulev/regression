package models

// Category соответствует таблице categories
type Category struct {
	ID   int64  `db:"id" json:"id"`
	Name string `db:"name" json:"name"` // CHECK: IN ('aggregate', 'binder', 'filler', 'modifier', 'water')
}

// Ingredient соответствует таблице ingredients
type Ingredient struct {
	ID         int64   `db:"id" json:"id"`
	Name       string  `db:"name" json:"name"`
	Density    float64 `db:"density" json:"density"`
	CategoryID int64   `db:"category_id" json:"category_id"`
	CreatedAt  int64   `db:"created_at" json:"created_at"` // Unix timestamp
	UpdatedAt  int64   `db:"updated_at" json:"updated_at"` // Unix timestamp
}

// TargetProperty соответствует таблице target_properties
type TargetProperty struct {
	ID          int64   `db:"id" json:"id"`
	Name        string  `db:"name" json:"name"` // CHECK: IN ('strength', 'density', 'water_resistance')
	Unit        string  `db:"unit" json:"unit"`
	MinValue    float64 `db:"min_value" json:"min_value"`
	MaxValue    float64 `db:"max_value" json:"max_value"`
	Description string  `db:"description" json:"description"`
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
}

// Granulometric соответствует таблице granulometric (ГОСТ Р 58406)
type Granulometric struct {
	ID         int64   `db:"id" json:"id"`
	SampleID   int64   `db:"sample_id" json:"sample_id"`
	Sieve31500 float64 `db:"sieve_31500" json:"sieve_31500"` // 31.5 мм
	Sieve22400 float64 `db:"sieve_22400" json:"sieve_22400"` // 22.4 мм
	Sieve16000 float64 `db:"sieve_16000" json:"sieve_16000"` // 16.0 мм
	Sieve11200 float64 `db:"sieve_11200" json:"sieve_11200"` // 11.2 мм
	Sieve8000  float64 `db:"sieve_8000" json:"sieve_8000"`   // 8.0 мм
	Sieve5600  float64 `db:"sieve_5600" json:"sieve_5600"`   // 5.6 мм
	Sieve4000  float64 `db:"sieve_4000" json:"sieve_4000"`   // 4.0 мм
	Sieve2000  float64 `db:"sieve_2000" json:"sieve_2000"`   // 2.0 мм
	Sieve0125  float64 `db:"sieve_0125" json:"sieve_0125"`   // 0.125 мм
	Sieve0063  float64 `db:"sieve_0063" json:"sieve_0063"`   // 0.063 мм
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
	Sample        Sample              `json:"sample"`
	Recipe        []RecipeComposition `json:"recipe"`
	Granulometric Granulometric       `json:"granulometric"`
	TestResults   []TestResult        `json:"test_results"`
}

type PredictRequest struct {
	Recipe        []RecipeRequest `json:"recipe"`
	Granulometric Granulometric   `json:"granulometric"`
}

type RecipeRequest struct {
	IngredientID int64    `db:"ingredient_id" json:"ingredient_id"`
	Density      *float64 `db:"density" json:"density"` // Nullable (NULL если не указано)
	MassKg       float64  `db:"mass_kg" json:"mass_kg"` // CHECK >= 0
}

type FlatSampleData struct {
	SampleID int64              `json:"sample_id"`
	Features map[string]float64 `json:"features"` // Признаки
	Targets  map[string]float64 `json:"targets"`  // Целевые переменные
}
