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
    ('aggregate'), ('binder'), ('filler'), ('modifier');

CREATE TABLE IF NOT EXISTS ingredients (
    id INTEGER PRIMARY KEY,  
    name TEXT NOT NULL UNIQUE,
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
    min_value REAL,
    max_value REAL,
    description TEXT,
    gost_reference TEXT  -- например, "ГОСТ 58406.2-2020"
);

INSERT OR IGNORE INTO target_properties (name, unit, min_value, max_value, description, gost_reference) VALUES 
    ('bulk_density', 'г/см³', 2.3, 2.5, 'Фактическая объемная плотность образца', 'ГОСТ 58406.2-2020'),
    ('max_density', 'г/см³', 2.4, 2.6, 'Теоретическая максимальная плотность', 'ГОСТ 58406.2-2020'),
    ('air_voids', '%', 3.5, 5.5, 'Пористость минеральной части', 'ГОСТ 58406.2-2020'),
    ('voids_in_mineral_aggregate', '%', 12.0, 15.0, 'Не менее указанного значения', 'ГОСТ 58406.2-2020'),
    ('voids_filled_with_bitumen_binders', '%', 65.0, 78.0, 'Доля пустот, занятых битумом', 'ГОСТ 58406.2-2020'),
    ('average_track_depth', 'мм', 0.0, 4.0, 'По Маршаллу, не более', 'ГОСТ 58406.2-2020'),
    ('water_resistance', '', 0.85, 1.0, 'Отношение прочности после насыщения к сухой', 'ГОСТ 58406.2-2020'),
    ('marshall_destructive_load', 'Н', 5340, 10000, 'Минимум 5340 Н', 'ГОСТ 58406.2-2020'),
    ('marshall_deformation', 'мм', 2.0, 4.0, 'От 2.0 до 4.0 мм', 'ГОСТ 58406.2-2020');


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
    mixture_type TEXT NOT NULL CHECK(mixture_type IN ('A', 'B', 'C', 'D', 'E')), -- тип смеси по ГОСТ
    has_pav INTEGER DEFAULT 0 CHECK(has_pav IN (0, 1)), -- наличие ПАВ
    created_at INTEGER DEFAULT (strftime('%s', 'now')),
    updated_at INTEGER DEFAULT (strftime('%s', 'now'))
);

-- Таблица состава смеси (на 1 тонну или на замес)
CREATE TABLE IF NOT EXISTS recipe_composition (
    id INTEGER PRIMARY KEY,
    sample_id INTEGER NOT NULL REFERENCES samples(id) ON DELETE CASCADE,
    ingredient_id INTEGER NOT NULL REFERENCES ingredients(id) ON DELETE CASCADE,
    average_density REAL,
    true_density REAL,
    mass_kg_per_ton REAL NOT NULL CHECK(mass_kg_per_ton >= 0),  -- масса компонента на 1 тонну смеси
    mass_kg_per_batch REAL,                                     -- масса на замес (если известна)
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
    
    -- Проход через сита (cumulative passing), % по массе
    sieve_45 REAL NOT NULL CHECK(sieve_45 BETWEEN 0 AND 100),     -- 45 мм
    sieve_315 REAL NOT NULL CHECK(sieve_315 BETWEEN 0 AND 100),   -- 31.5 мм
    sieve_224 REAL NOT NULL CHECK(sieve_224 BETWEEN 0 AND 100),   -- 22.4 мм
    sieve_16 REAL NOT NULL CHECK(sieve_16 BETWEEN 0 AND 100),     -- 16 мм
    sieve_112 REAL NOT NULL CHECK(sieve_112 BETWEEN 0 AND 100),   -- 11.2 мм
    sieve_8 REAL NOT NULL CHECK(sieve_8 BETWEEN 0 AND 100),       -- 8 мм
    sieve_56 REAL NOT NULL CHECK(sieve_56 BETWEEN 0 AND 100),     -- 5.6 мм
    sieve_4 REAL NOT NULL CHECK(sieve_4 BETWEEN 0 AND 100),       -- 4 мм
    sieve_2 REAL NOT NULL CHECK(sieve_2 BETWEEN 0 AND 100),       -- 2 мм
    sieve_1 REAL NOT NULL CHECK(sieve_1 BETWEEN 0 AND 100),       -- 1 мм
    sieve_063 REAL NOT NULL CHECK(sieve_063 BETWEEN 0 AND 100),   -- 0.63 мм
    sieve_0063 REAL NOT NULL CHECK(sieve_0063 BETWEEN 0 AND 100), -- 0.063 мм
    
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
    required_min REAL,        -- Требование по ГОСТ (минимум)
    required_max REAL,        -- Требование по ГОСТ (максимум)
    actual_value REAL NOT NULL, -- Фактическое значение
    created_at INTEGER DEFAULT (strftime('%s', 'now')), 
    UNIQUE(sample_id, target_property_id)
);

CREATE INDEX IF NOT EXISTS idx_results_sample ON test_results(sample_id);
CREATE INDEX IF NOT EXISTS idx_results_property ON test_results(target_property_id);

CREATE TABLE IF NOT EXISTS mixture_fraction_content (
    id INTEGER PRIMARY KEY,
    sample_id INTEGER NOT NULL REFERENCES samples(id) ON DELETE CASCADE,
    ingredient_id INTEGER NOT NULL REFERENCES ingredients(id) ON DELETE CASCADE,
    fraction_percent REAL NOT NULL CHECK(fraction_percent BETWEEN 0 AND 100), -- % от общей массы смеси
    UNIQUE(sample_id, ingredient_id)
);

CREATE INDEX IF NOT EXISTS idx_mixture_fraction_sample ON mixture_fraction_content(sample_id);


CREATE TABLE IF NOT EXISTS mixing_parameters (
    id INTEGER PRIMARY KEY,
    sample_id INTEGER NOT NULL REFERENCES samples(id) ON DELETE CASCADE,
    total_mix_mass_kg REAL NOT NULL,             -- Общая масса смеси на замес (кг)
    bitumen_mass_kg REAL NOT NULL,               -- Масса битума на замес (кг)
    pav_present INTEGER DEFAULT 0 CHECK(pav_present IN (0, 1)), -- Наличие ПАВ
    pav_percent_in_bitumen REAL,                 -- % ПАВ в битуме (если есть)
    UNIQUE(sample_id)
);

CREATE INDEX IF NOT EXISTS idx_mixing_sample ON mixing_parameters(sample_id);