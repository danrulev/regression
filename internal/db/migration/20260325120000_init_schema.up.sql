-- Включаем поддержку внешних ключей (обязательно при каждом подключении!)
PRAGMA foreign_keys = ON;

-- =============================================================================
-- 1. СПРАВОЧНИКИ
-- =============================================================================

CREATE TABLE IF NOT EXISTS categories (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE CHECK(name IN ('aggregate', 'binder', 'filler', 'modifier', 'water'))
);

INSERT OR IGNORE INTO categories (name) VALUES 
    ('aggregate'), ('binder'), ('filler'), ('modifier'), ('water');

CREATE TABLE IF NOT EXISTS ingredients (
    id INTEGER PRIMARY KEY,  
    name TEXT NOT NULL UNIQUE,
    density REAL NOT NULL,
    category_id INTEGER NOT NULL REFERENCES categories(id) ON DELETE CASCADE,
    created_at INTEGER DEFAULT (strftime('%s', 'now')),
    updated_at INTEGER DEFAULT (strftime('%s', 'now'))
);

CREATE INDEX IF NOT EXISTS idx_ingredients_category ON ingredients(category_id);

-- =============================================================================
-- 2. ЦЕЛЕВЫЕ СВОЙСТВА (что прогнозируем)
-- =============================================================================

CREATE TABLE IF NOT EXISTS target_properties (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    unit TEXT NOT NULL,
    min_value REAL,  -- Для валидации аномальных прогнозов
    max_value REAL,
    description TEXT
);

INSERT OR IGNORE INTO target_properties (name, unit, min_value, max_value) VALUES 
    ('max_density', 'g/cm3', 0.0, 10000.0),
    ('bulk_density', 'g/cm3', 0.0, 10000.0),
    ('air_voids_pct', '%', 3.5, 6.0),
    ('voids_in_mineral_aggregate_pct', '%', 12.0, 100.0),
    ('bitumen_filled_voids_pct', '%', 65.0, 78.0),
    ('water_resistance', 'coef', 0.5, 1.0),
    ('rut_depth_mm', 'mm', 0.0, 6.0);

-- =============================================================================
-- 4. ОБРАЗЦЫ И РЕЦЕПТЫ
-- =============================================================================

CREATE TABLE IF NOT EXISTS samples (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    type VARCHAR,
    is_valid_for_training INTEGER DEFAULT 1 CHECK(is_valid_for_training IN (0, 1)),
    created_at INTEGER DEFAULT (strftime('%s', 'now')),
    updated_at INTEGER DEFAULT (strftime('%s', 'now'))
);

CREATE TABLE IF NOT EXISTS recipe_composition (
    id INTEGER PRIMARY KEY,
    sample_id INTEGER NOT NULL REFERENCES samples(id) ON DELETE CASCADE,
    ingredient_id INTEGER NOT NULL REFERENCES ingredients(id) ON DELETE CASCADE,
    density REAL,                         -- Плотность конкретного компонента в этом рецепте
    content_pct REAL NOT NULL CHECK(content_pct BETWEEN 0 AND 100),
    UNIQUE(sample_id, ingredient_id)
);

CREATE INDEX IF NOT EXISTS idx_recipe_sample ON recipe_composition(sample_id);
CREATE INDEX IF NOT EXISTS idx_recipe_ingredient ON recipe_composition(ingredient_id);

-- =============================================================================
-- 5. ГРАНУЛОМЕТРИЯ (Оптимизировано: ключевые сита)
-- =============================================================================

CREATE TABLE IF NOT EXISTS granulometric (
    id INTEGER PRIMARY KEY,
    sample_id INTEGER NOT NULL REFERENCES samples(id) ON DELETE CASCADE,
    sieve_31500 REAL NOT NULL CHECK(sieve_31500 BETWEEN 0 AND 100), -- 31.5 мм
    sieve_22400 REAL NOT NULL CHECK(sieve_22400 BETWEEN 0 AND 100), -- 22.4 мм
    sieve_16000 REAL NOT NULL CHECK(sieve_16000 BETWEEN 0 AND 100), -- 16.0 мм
    sieve_11200 REAL NOT NULL CHECK(sieve_11200 BETWEEN 0 AND 100), -- 11.2 мм
    sieve_8000  REAL NOT NULL CHECK(sieve_8000 BETWEEN 0 AND 100),  -- 8.0 мм
    sieve_5600  REAL NOT NULL CHECK(sieve_5600 BETWEEN 0 AND 100),  -- 5.6 мм
    sieve_4000  REAL NOT NULL CHECK(sieve_4000 BETWEEN 0 AND 100),  -- 4.0 мм
    sieve_2000  REAL NOT NULL CHECK(sieve_2000 BETWEEN 0 AND 100),  -- 2.0 мм
    sieve_0125  REAL NOT NULL CHECK(sieve_0125 BETWEEN 0 AND 100),  -- 0.125 мм
    sieve_0063  REAL NOT NULL CHECK(sieve_0063 BETWEEN 0 AND 100),  -- 0.063 мм
    UNIQUE(sample_id)
);

CREATE INDEX IF NOT EXISTS idx_granulometric_sample ON granulometric(sample_id);

-- =============================================================================
-- 6. РЕЗУЛЬТАТЫ ИСПЫТАНИЙ
-- =============================================================================

CREATE TABLE IF NOT EXISTS test_results (
    id INTEGER PRIMARY KEY,
    sample_id INTEGER NOT NULL REFERENCES samples(id) ON DELETE CASCADE,
    target_property_id INTEGER NOT NULL REFERENCES target_properties(id) ON DELETE CASCADE,
    property_value REAL NOT NULL,
    created_at INTEGER DEFAULT (strftime('%s', 'now')), 
    UNIQUE(sample_id, target_property_id)
);

CREATE INDEX IF NOT EXISTS idx_results_sample ON test_results(sample_id);
CREATE INDEX IF NOT EXISTS idx_results_property ON test_results(target_property_id);