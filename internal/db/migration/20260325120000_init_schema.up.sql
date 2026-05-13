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
    name TEXT NOT NULL UNIQUE CHECK(name IN ('strength', 'density', 'water_resistance')),
    unit TEXT NOT NULL,
    min_value REAL,  -- Для валидации аномальных прогнозов
    max_value REAL,
    description TEXT
);

INSERT OR IGNORE INTO target_properties (name, unit, min_value, max_value) VALUES 
    ('strength', 'MPa', 1.0, 20.0),
    ('density', 'g/cm3', 2.0, 3.0),
    ('water_resistance', 'coef', 0.5, 1.0);

-- =============================================================================
-- 3. КОЭФФИЦИЕНТЫ МОДИФИКАТОРОВ
-- =============================================================================

CREATE TABLE IF NOT EXISTS ingredient_activity_coefficients (
    id INTEGER PRIMARY KEY,
    ingredient_id INTEGER NOT NULL REFERENCES ingredients(id) ON DELETE CASCADE,
    target_property_id INTEGER NOT NULL REFERENCES target_properties(id) ON DELETE CASCADE,
    activity_coef REAL NOT NULL DEFAULT 1.0,
    UNIQUE(ingredient_id, target_property_id)
);

CREATE INDEX IF NOT EXISTS idx_ingredient_lookup ON ingredient_activity_coefficients(ingredient_id, target_property_id);

-- =============================================================================
-- 4. ОБРАЗЦЫ И РЕЦЕПТЫ
-- =============================================================================

CREATE TABLE IF NOT EXISTS samples (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    is_valid_for_training INTEGER DEFAULT 1 CHECK(is_valid_for_training IN (0, 1)),
    created_at INTEGER DEFAULT (strftime('%s', 'now')),
    updated_at INTEGER DEFAULT (strftime('%s', 'now'))
);

CREATE TABLE IF NOT EXISTS recipe_composition (
    id INTEGER PRIMARY KEY,
    sample_id INTEGER NOT NULL REFERENCES samples(id) ON DELETE CASCADE,
    ingredient_id INTEGER NOT NULL REFERENCES ingredients(id) ON DELETE CASCADE,
    density REAL,                         -- Плотность конкретного компонента в этом рецепте
    mass_kg REAL NOT NULL CHECK(mass_kg >= 0),  -- Масса в КГ (на тонну смеси) >= 0 (0 = компонент не используется)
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
    
    -- масса прохода через сито (cumulative passing) в сервисном слое подсчет
    sieve_0071 REAL NOT NULL CHECK(sieve_0071 BETWEEN 0 AND 100),   -- 0.071 мм
    sieve_0315 REAL NOT NULL CHECK(sieve_0315 BETWEEN 0 AND 100),   -- 0.315 мм
    sieve_0630 REAL NOT NULL CHECK(sieve_0630 BETWEEN 0 AND 100),   -- 0.63 мм
    sieve_2500 REAL NOT NULL CHECK(sieve_2500 BETWEEN 0 AND 100),   -- 2.5 мм
    sieve_5000 REAL NOT NULL CHECK(sieve_5000 BETWEEN 0 AND 100),   -- 5.0 мм
    sieve_10000 REAL NOT NULL CHECK(sieve_10000 BETWEEN 0 AND 100), -- 10.0 мм
    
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