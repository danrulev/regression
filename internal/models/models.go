package models

import (
	"database/sql"
)

// =============================================================================
// 1. СПРАВОЧНИКИ
// =============================================================================

// Category соответствует таблице categories
type Category struct {
	ID   int64  `db:"id" json:"id"`
	Name string `db:"name" json:"name"` // CHECK: IN ('aggregate', 'binder', 'filler', 'modifier', 'water')
}

// Ingredient соответствует таблице ingredients
type Ingredient struct {
	ID         int64  `db:"id" json:"id"`
	Name       string `db:"name" json:"name"`
	CategoryID int64  `db:"category_id" json:"category_id"`
	CreatedAt  int64  `db:"created_at" json:"created_at"` // Unix timestamp
	UpdatedAt  int64  `db:"updated_at" json:"updated_at"` // Unix timestamp
}

// =============================================================================
// 2. ЦЕЛЕВЫЕ СВОЙСТВА
// =============================================================================

// TargetProperty соответствует таблице target_properties
type TargetProperty struct {
	ID            int64   `db:"id" json:"id"`
	Name          string  `db:"name" json:"name"`
	Unit          string  `db:"unit" json:"unit"`
	MinValue      float64 `db:"min_value" json:"min_value"`
	MaxValue      float64 `db:"max_value" json:"max_value"`
	Description   string  `db:"description" json:"description,omitempty"`
	GOSTReference string  `db:"gost_reference" json:"gost_reference,omitempty"`
}

// =============================================================================
// 3. КОЭФФИЦИЕНТЫ АКТИВНОСТИ
// =============================================================================

// IngredientActivityCoefficient соответствует таблице ingredient_activity_coefficients
type IngredientActivityCoefficient struct {
	ID               int64   `db:"id" json:"id"`
	IngredientID     int64   `db:"ingredient_id" json:"ingredient_id"`
	TargetPropertyID int64   `db:"target_property_id" json:"target_property_id"`
	ActivityCoef     float64 `db:"activity_coef" json:"activity_coef"`
}

// =============================================================================
// 4. ОБРАЗЦЫ И РЕЦЕПТЫ
// =============================================================================

// Sample соответствует таблице samples (ОБНОВЛЁННАЯ СТРУКТУРА)
type Sample struct {
	ID          int64  `db:"id" json:"id"`
	Name        string `db:"name" json:"name"`
	MixtureType string `db:"mixture_type" json:"mixture_type"` // NEW: "A", "B", "C", "D", "E"
	HasPAV      bool   `db:"has_pav" json:"has_pav"`           // NEW: наличие ПАВ (0/1)
	CreatedAt   int64  `db:"created_at" json:"created_at"`     // Unix timestamp
	UpdatedAt   int64  `db:"updated_at" json:"updated_at"`     // Unix timestamp
}

// RecipeComposition соответствует таблице recipe_composition (ОБНОВЛЁННАЯ СТРУКТУРА)
type RecipeComposition struct {
	ID             int64           `db:"id" json:"id"`
	SampleID       int64           `db:"sample_id" json:"sample_id"`
	AverageDensity *float64        `db:"average_density" json:"average_density,omitempty"`
	TrueDensity    *float64        `db:"true_density" json:"true_density,omitempty"`
	IngredientID   int64           `db:"ingredient_id" json:"ingredient_id"`
	MassKgPerTon   float64         `db:"mass_kg_per_ton" json:"mass_kg_per_ton"`     // NEW: масса на тонну (обязательно)
	MassKgPerBatch sql.NullFloat64 `db:"mass_kg_per_batch" json:"mass_kg_per_batch"` // NEW: масса на замес (опционально)
}

// =============================================================================
// 5. ГРАНУЛОМЕТРИЯ (12 сит вместо 6)
// =============================================================================

// Granulometric соответствует таблице granulometric (ОБНОВЛЁННАЯ СТРУКТУРА)
type Granulometric struct {
	ID       int64 `db:"id" json:"id"`
	SampleID int64 `db:"sample_id" json:"sample_id"`

	// Проход через сита (cumulative passing), % по массе
	Sieve45   float64 `db:"sieve_45" json:"sieve_45"`     // 45.0 мм
	Sieve315  float64 `db:"sieve_315" json:"sieve_315"`   // 31.5 мм
	Sieve224  float64 `db:"sieve_224" json:"sieve_224"`   // 22.4 мм
	Sieve16   float64 `db:"sieve_16" json:"sieve_16"`     // 16.0 мм
	Sieve112  float64 `db:"sieve_112" json:"sieve_112"`   // 11.2 мм
	Sieve8    float64 `db:"sieve_8" json:"sieve_8"`       // 8.0 мм
	Sieve56   float64 `db:"sieve_56" json:"sieve_56"`     // 5.6 мм
	Sieve4    float64 `db:"sieve_4" json:"sieve_4"`       // 4.0 мм
	Sieve2    float64 `db:"sieve_2" json:"sieve_2"`       // 2.0 мм
	Sieve1    float64 `db:"sieve_1" json:"sieve_1"`       // 1.0 мм
	Sieve063  float64 `db:"sieve_063" json:"sieve_063"`   // 0.63 мм
	Sieve0063 float64 `db:"sieve_0063" json:"sieve_0063"` // 0.063 мм
}

// =============================================================================
// 6. РЕЗУЛЬТАТЫ ИСПЫТАНИЙ (с требованиями ГОСТ)
// =============================================================================

// TestResult соответствует таблице test_results (ОБНОВЛЁННАЯ СТРУКТУРА)
type TestResult struct {
	ID               int64           `db:"id" json:"id"`
	SampleID         int64           `db:"sample_id" json:"sample_id"`
	TargetPropertyID int64           `db:"target_property_id" json:"target_property_id"`
	RequiredMin      sql.NullFloat64 `db:"required_min" json:"required_min"` // NEW: мин. требование ГОСТ
	RequiredMax      sql.NullFloat64 `db:"required_max" json:"required_max"` // NEW: макс. требование ГОСТ
	ActualValue      float64         `db:"actual_value" json:"actual_value"` // RENAMED: было property_value
	CreatedAt        int64           `db:"created_at" json:"created_at"`     // Unix timestamp
}

// =============================================================================
// 7. НОВЫЕ ТАБЛИЦЫ
// =============================================================================

// MixtureFractionContent соответствует таблице mixture_fraction_content
type MixtureFractionContent struct {
	ID              int64   `db:"id" json:"id"`
	SampleID        int64   `db:"sample_id" json:"sample_id"`
	IngredientID    int64   `db:"ingredient_id" json:"ingredient_id"`
	FractionPercent float64 `db:"fraction_percent" json:"fraction_percent"` // 0..100
}

// MixingParameters соответствует таблице mixing_parameters
type MixingParameters struct {
	ID                  int64           `db:"id" json:"id"`
	SampleID            int64           `db:"sample_id" json:"sample_id"`
	TotalMixMassKg      float64         `db:"total_mix_mass_kg" json:"total_mix_mass_kg"`           // Общая масса замеса, кг
	BitumenMassKg       float64         `db:"bitumen_mass_kg" json:"bitumen_mass_kg"`               // Масса битума, кг
	PAVPresent          bool            `db:"pav_present" json:"pav_present"`                       // Наличие ПАВ (0/1)
	PAVPercentInBitumen sql.NullFloat64 `db:"pav_percent_in_bitumen" json:"pav_percent_in_bitumen"` // % ПАВ в битуме (опционально)
}

// =============================================================================
// 8. DTO ДЛЯ СОЗДАНИЯ/ЭКСПОРТА/ПРОГНОЗИРОВАНИЯ
// =============================================================================

// CreateFullSample — данные для создания полного образца
type CreateFullSample struct {
	Sample          SampleBase             `json:"sample"`
	Recipe          []RecipeComponent      `json:"recipe"`
	Granulometric   GranulometricData      `json:"granulometric"`
	TestResults     []TestResultInput      `json:"test_results"`
	FractionContent []FractionContent      `json:"fraction_content,omitempty"` // NEW
	MixingParams    *MixingParametersInput `json:"mixing_params,omitempty"`    // NEW (pointer, т.к. опционально)
}

// SampleBase — базовые данные образца (без ID и timestamps)
type SampleBase struct {
	Name        string `json:"name"`
	MixtureType string `json:"mixture_type"` // "A", "B", "C", "D", "E"
	HasPAV      bool   `json:"has_pav"`
}

// RecipeComponent — компонент рецепта (для создания)
type RecipeComponent struct {
	IngredientID   int64    `json:"ingredient_id"`
	AverageDensity *float64 `json:"average_density,omitempty"`
	TrueDensity    *float64 `json:"true_density,omitempty"`
	MassKgPerTon   float64  `json:"mass_kg_per_ton"`             // Обязательно
	MassKgPerBatch *float64 `json:"mass_kg_per_batch,omitempty"` // Опционально
}

// GranulometricData — гранулометрия (для создания)
type GranulometricData struct {
	Sieve45   float64 `json:"sieve_45"`
	Sieve315  float64 `json:"sieve_315"`
	Sieve224  float64 `json:"sieve_224"`
	Sieve16   float64 `json:"sieve_16"`
	Sieve112  float64 `json:"sieve_112"`
	Sieve8    float64 `json:"sieve_8"`
	Sieve56   float64 `json:"sieve_56"`
	Sieve4    float64 `json:"sieve_4"`
	Sieve2    float64 `json:"sieve_2"`
	Sieve1    float64 `json:"sieve_1"`
	Sieve063  float64 `json:"sieve_063"`
	Sieve0063 float64 `json:"sieve_0063"`
}

// TestResultInput — результат испытания (для создания)
type TestResultInput struct {
	TargetPropertyID int64    `json:"target_property_id"`
	RequiredMin      *float64 `json:"required_min,omitempty"` // Опционально
	RequiredMax      *float64 `json:"required_max,omitempty"` // Опционально
	ActualValue      float64  `json:"actual_value"`
}

// FractionContent — содержание фракций (для создания)
type FractionContent struct {
	IngredientID int64   `json:"ingredient_id"`
	Percent      float64 `json:"percent"` // 0..100
}

// MixingParametersInput — параметры замешивания (для создания)
type MixingParametersInput struct {
	TotalMixMassKg      float64  `json:"total_mix_mass_kg"`
	BitumenMassKg       float64  `json:"bitumen_mass_kg"`
	PAVPresent          bool     `json:"pav_present"`
	PAVPercentInBitumen *float64 `json:"pav_percent_in_bitumen,omitempty"`
}

// ExportFullSample — полный экспорт образца со всеми связанными данными
type ExportFullSample struct {
	Sample          Sample                          `json:"sample"`
	Recipe          []RecipeComposition             `json:"recipe"`
	Granulometric   Granulometric                   `json:"granulometric"`
	TestResults     []TestResult                    `json:"test_results"`
	FractionContent []MixtureFractionContent        `json:"fraction_content,omitempty"`
	MixingParams    *MixingParameters               `json:"mixing_params,omitempty"`
	Coefficients    []IngredientActivityCoefficient `json:"coefficients,omitempty"`
}

// PredictRequest — запрос на прогнозирование (без ID образца)
type PredictRequest struct {
	Recipe        []RecipeRequest      `json:"recipe"`
	Granulometric GranulometricData    `json:"granulometric"`
	MixingParams  *MixingParamsPredict `json:"mixing_params,omitempty"` // Опционально для прогноза
}

// RecipeRequest — компонент рецепта для прогноза
type RecipeRequest struct {
	IngredientID   int64    `json:"ingredient_id"`
	AverageDensity *float64 `json:"average_density,omitempty"`
	TrueDensity    *float64 `json:"true_density,omitempty"`
	MassKgPerTon   float64  `json:"mass_kg_per_ton"`
}

// MixingParamsPredict — параметры замешивания для прогноза
type MixingParamsPredict struct {
	TotalMixMassKg      float64  `json:"total_mix_mass_kg"`
	BitumenMassKg       float64  `json:"bitumen_mass_kg"`
	PAVPresent          bool     `json:"pav_present"`
	PAVPercentInBitumen *float64 `json:"pav_percent_in_bitumen,omitempty"`
}

// FlatSampleData — плоская структура для ML-моделей
type FlatSampleData struct {
	SampleID int64              `json:"sample_id"`
	Features map[string]float64 `json:"features"` // Признаки (рецепт + гранулометрия + параметры)
	Targets  map[string]float64 `json:"targets"`  // Целевые переменные (результаты испытаний)
}

// =============================================================================
// Вспомогательная структура для фильтрации (добавить в models или repository)
// =============================================================================

// SampleFilter — параметры фильтрации для GetFullSamples
// Все поля опциональны (pointer), nil = не фильтровать
type SampleFilter struct {
	MixtureType  *string `json:"mixture_type,omitempty"`   // "A", "B", "C", "D", "E"
	HasPAV       *bool   `json:"has_pav,omitempty"`        // true/false
	MinCreatedAt *int64  `json:"min_created_at,omitempty"` // Unix timestamp
	MaxCreatedAt *int64  `json:"max_created_at,omitempty"` // Unix timestamp
	Limit        *int    `json:"limit,omitempty"`          // Макс. количество записей
	Offset       *int    `json:"offset,omitempty"`         // Смещение для пагинации
}
