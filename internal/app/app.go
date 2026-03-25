package app

import (
	"context"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"regression/internal/config"
	"regression/internal/db"
	"regression/internal/repository"
	"regression/internal/service"
	"regression/pkg/logger"

	"github.com/jmoiron/sqlx"
	"go.uber.org/zap"
)

func getModeFromArgs() string {
	// go run main.go predict
	// os.Args[0] = путь к main.go
	// os.Args[1] = "predict"
	if len(os.Args) > 1 {
		mode := os.Args[1]
		if mode == "prepare" || mode == "predict" || mode == "seed" {
			return mode
		}
	}
	return "" // Пусть конфиг решает
}

func Run() {
	cfg, err := config.NewConfig()
	if err != nil {
		log.Fatal(err)
		return
	}

	cliMode := getModeFromArgs()
	if cliMode != "" {
		cfg.App.Mode = cliMode
	}

	// Валидация режима
	if cfg.App.Mode != "prepare" && cfg.App.Mode != "predict" && cfg.App.Mode != "seed" {
		log.Fatalf("Invalid mode: %s. Use 'prepare' or 'predict'\nUsage: go run main.go [prepare|predict|seed]", cfg.App.Mode)
		return
	}

	logInstance, err := logger.New(cfg.Logger)
	if err != nil {
		log.Fatalf("failed to init logger: %w", err)
		return
	}

	logInstance.Info("Starting app", zap.String("mode", cfg.App.Mode))
	dbConn, err := db.New(cfg.DB.LocalPath, logInstance)
	if err != nil {
		logInstance.Fatal("DB connection failed", zap.Error(err))
	}
	logInstance.Info("Database connected", zap.String("path", cfg.DB.LocalPath))

	if err := runMigrations(dbConn, logInstance); err != nil {
		logInstance.Fatal("Migration failed", zap.Error(err))
	}

	logInstance.Info("initializing repository")
	repo := repository.NewRepository(dbConn)

	ctx := context.Background()

	switch cfg.App.Mode {
	case "prepare":
		runPrepareMode(ctx, cfg, repo, logInstance)
	case "predict":
		runPredictMode(ctx, cfg, repo, logInstance)
	case "seed":
		runSeedMode(ctx, cfg, repo, logInstance)
	default:
		logInstance.Fatal("Unknown mode", zap.String("mode", cfg.App.Mode))
	}
}

func runPrepareMode(
	ctx context.Context,
	cfg *config.Config,
	repo *repository.Repository,
	log *zap.Logger,
) {

	svc := service.NewNormalizationService(repo)

	// Создаём директорию экспорта
	if err := os.MkdirAll(cfg.DB.ExportDir, 0755); err != nil {
		log.Fatal("create export dir", zap.Error(err))
	}

	result, err := svc.PrepareForPython(
		ctx,
		filepath.Join(cfg.DB.ExportDir, "training_data.csv"),
		filepath.Join(cfg.DB.ExportDir, "norm_params.json"),
	)
	if err != nil {
		log.Fatal("prepare data failed", zap.Error(err))
	}

	log.Info("✓ Data prepared for Python",
		zap.Int("samples", len(result.Samples)),
		zap.Int("features", len(result.FeatureOrder)),
		zap.String("csv", filepath.Join(cfg.DB.ExportDir, "training_data.csv")),
	)

	fmt.Println("\n📋 Next step: training")
}

// runPredictMode: загрузка модели и прогнозирование
func runPredictMode(
	ctx context.Context,
	cfg *config.Config,
	repo *repository.Repository,
	log *zap.Logger,
) {
	// 1. Загружаем обученную модель
	model, err := service.LoadPredictionModel(filepath.Join(cfg.DB.ExportDir, "model_coeffs.json"))
	if err != nil {
		log.Fatal("load model failed", zap.Error(err))
	}
	log.Info("✓ Model loaded",
		zap.Int("features", len(model.FeatureOrder)),
		zap.Strings("targets", model.TargetOrder),
	)

	// 2. Загружаем образец для прогноза (пример: последний валидный)
	// В реальности: получать образец из HTTP-запроса / CLI-аргументов / файла
	sample, err := repo.GetFullSample(ctx, 2) // ← заменить на реальную логику выбора
	if err != nil {
		log.Fatal("load sample for prediction", zap.Error(err))
	}

	debug := false
	for _, arg := range os.Args {
		if arg == "--debug" {
			debug = true
			break
		}
	}

	// 3. Делаем прогноз
	predictions, err := model.Predict(sample, debug)
	if err != nil {
		log.Fatal("prediction failed", zap.Error(err))
	}

	// 4. Выводим результат
	log.Info("✓ Prediction completed",
		zap.Int64("sample_id", sample.Sample.ID),
	)

	fmt.Println("\n🔮 Prediction results:")
	for _, target := range model.TargetOrder {
		fmt.Printf("   %s: %.4f %s\n",
			target,
			predictions[target],
			getTargetUnit(target), // вспомогательная функция
		)
	}
}

// getTargetUnit возвращает единицы измерения для таргета
func getTargetUnit(target string) string {
	switch target {
	case "strength_mpa":
		return "MPa"
	case "density_gcm3":
		return "g/cm³"
	case "water_resistance":
		return "coef"
	default:
		return ""
	}
}

func runMigrations(dbConn *sqlx.DB, log *zap.Logger) error {
	execPath, err := os.Executable()
	if err != nil {
		return fmt.Errorf("failed to get executable path: %w", err)
	}
	execDir := filepath.Dir(execPath)

	paths := []string{
		filepath.Join("internal", "db", "migration"),
		filepath.Join(execDir, "internal", "db", "migration"),
		filepath.Join(execDir, "migration"),
	}

	for _, p := range paths {
		if _, err := os.Stat(p); err == nil {
			log.Info("Running migrations", zap.String("path", p))
			if err := db.RunMigrations(dbConn, p, log); err != nil {
				return fmt.Errorf("migration failed: %w", err)
			}
			log.Info("Migrations completed")
			return nil
		}
	}

	log.Warn("Migration directory not found - skipping")
	return nil
}

func runSeedMode(ctx context.Context,
	cfg *config.Config,
	repo *repository.Repository,
	log *zap.Logger,
) {
	if err := db.Seed(ctx, cfg.DB.DataDir, repo); err != nil {
		log.Warn("seed error", zap.Error(err))
	}
}
