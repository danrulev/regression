package models

// Category соответствует таблице categories
type Category struct {
	ID   int64  `db:"id" json:"id"`
	Name string `db:"name" json:"name"`
}

// Ingredient соответствует таблице ingredients
type Ingredient struct {
	ID         int64    `db:"id" json:"id"`
	Name       string   `db:"name" json:"name"`
	Density    *float64 `db:"density" json:"density"`
	CategoryID int64    `db:"category_id" json:"category_id"`
	CreatedAt  int64    `db:"created_at" json:"created_at"`
	UpdatedAt  int64    `db:"updated_at" json:"updated_at"`
}

// TargetProperty соответствует таблице target_properties
type TargetProperty struct {
	ID          int64   `db:"id" json:"id"`
	Name        string  `db:"name" json:"name"`
	Unit        string  `db:"unit" json:"unit"`
	MinValue    float64 `db:"min_value" json:"min_value"`
	MaxValue    float64 `db:"max_value" json:"max_value"`
	Description string  `db:"description" json:"description,omitempty"` // Добавил описание, если нужно
}

// Sample соответствует таблице samples
type Sample struct {
	ID                 int64  `db:"id" json:"id"`
	Name               string `db:"name" json:"name"` // FIX: Добавлено поле Name
	Type               string `db:"type" json:"type"` // FIX: Добавлено поле Type
	IsValidForTraining bool   `db:"is_valid_for_training" json:"is_valid_for_training"`
	CreatedAt          int64  `db:"created_at" json:"created_at"`
	UpdatedAt          int64  `db:"updated_at" json:"updated_at"`
}

// RecipeComposition соответствует таблице recipe_composition
// FIX: Убраны поля Name и CategoryID, так как их нет в таблице recipe_composition.
// Если они нужны для JSON ответа, их нужно мапить отдельно или использовать другую структуру для ответа.
type RecipeComposition struct {
	ID           int64    `db:"id" json:"id"`
	SampleID     int64    `db:"sample_id" json:"sample_id"`
	IngredientID int64    `db:"ingredient_id" json:"ingredient_id"`
	Density      *float64 `db:"density" json:"density"`
	ContentPct   float64  `db:"content_pct" json:"content_pct"`

	// FIX: Эти поля нужны для JOIN запроса, но их нет в таблице recipe_composition.
	// Мы добавим их сюда временно для маппинга sqlx, но пометим игнором для JSON если не нужны,
	// или оставим, если фронтенду нужно имя ингредиента сразу.
	IngredientName string `db:"name" json:"ingredient_name,omitempty"`    // FIX: Map from JOIN
	CategoryID     int64  `db:"category_id" json:"category_id,omitempty"` // FIX: Map from JOIN
}

// Granulometric соответствует таблице granulometric
type Granulometric struct {
	ID         int64   `db:"id" json:"id"`
	SampleID   int64   `db:"sample_id" json:"sample_id"`
	Sieve31500 float64 `db:"sieve_31500" json:"sieve_31500"`
	Sieve22400 float64 `db:"sieve_22400" json:"sieve_22400"`
	Sieve16000 float64 `db:"sieve_16000" json:"sieve_16000"`
	Sieve11200 float64 `db:"sieve_11200" json:"sieve_11200"`
	Sieve8000  float64 `db:"sieve_8000" json:"sieve_8000"`
	Sieve5600  float64 `db:"sieve_5600" json:"sieve_5600"`
	Sieve4000  float64 `db:"sieve_4000" json:"sieve_4000"`
	Sieve2000  float64 `db:"sieve_2000" json:"sieve_2000"`
	Sieve0125  float64 `db:"sieve_0125" json:"sieve_0125"`
	Sieve0063  float64 `db:"sieve_0063" json:"sieve_0063"`
}

// TestResult соответствует таблице test_results
type TestResult struct {
	ID               int64   `db:"id" json:"id"`
	SampleID         int64   `db:"sample_id" json:"sample_id"`
	TargetPropertyID int64   `db:"target_property_id" json:"target_property_id"`
	PropertyValue    float64 `db:"property_value" json:"property_value"`
	CreatedAt        int64   `db:"created_at" json:"created_at"`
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
	IngredientID int64    `json:"ingredient_id"`
	Density      *float64 `json:"density"`
	Content      float64  `json:"content"`
}

type FlatSampleData struct {
	SampleID int64              `json:"sample_id"`
	Features map[string]float64 `json:"features"`
	Targets  map[string]float64 `json:"targets"`
}
