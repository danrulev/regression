package app

import (
	"context"
	"fmt"
	"log"
	"os"
	"os/signal"
	"path/filepath"
	"regression/internal/config"
	"regression/internal/db"
	"regression/internal/handler"
	"regression/internal/repository"
	"regression/internal/server"
	"regression/internal/service"
	"regression/pkg/logger"
	"syscall"
	"time"

	"github.com/jmoiron/sqlx"
	"go.uber.org/zap"
)

func getParsedModelPath(defaultPath string) string {
	// Поддерживаем: go run main.go predict --model export/model_tree.json
	// Ищем флаг --model в os.Args
	for i, arg := range os.Args {
		if arg == "--model" && i+1 < len(os.Args) {
			return os.Args[i+1]
		}
		// Также поддерживаем формат --model=path
		if len(arg) > 8 && arg[:8] == "--model=" {
			return arg[8:]
		}
	}
	return defaultPath
}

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
		log.Fatalf("failed to init logger: %v", err)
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
	modelPath := getParsedModelPath(filepath.Join(cfg.DB.ExportDir, "model_coeffs.json"))
	// 1. Загружаем обученную модель
	model, err := service.LoadPredictionModel(modelPath, repo)
	if err != nil {
		log.Fatal("load model failed", zap.Error(err))
	}
	log.Info("✓ Model loaded",
		zap.Int("features", len(model.FeatureOrder)),
		zap.Strings("targets", model.TargetOrder),
	)

	ingredients := service.NewIngredientsService(repo)

	hand := handler.NewHandler(model, ingredients, log)

	srv := server.NewServer(cfg.Server, hand.Init())

	log.Info("Starting server", zap.String("address", cfg.Server.Host+":"+cfg.Server.Port))
	go func() {
		if err := srv.Start(); err != nil {
			log.Fatal("server stopped", zap.Error(err))
		}
	}()

	log.Info("server started")

	signalChan := make(chan os.Signal, 1)
	signal.Notify(signalChan, syscall.SIGINT, syscall.SIGTERM)
	<-signalChan

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	err = srv.Shutdown(ctx)
	if err != nil {
		log.Fatal("server shutdown failed", zap.Error(err))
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
	log.Info("Seed complete. Next step is to run the PREPARE mode")
}
