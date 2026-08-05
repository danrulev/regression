1. Пайплайн
seed -> prepare -> train -> predict

go run main.go seed
go run main.go prepare

2. Анализ параметров 
python python/diagnose_data.py           диагностика данных
python python/check_correlations.py      проверка корреляций
python python/analyze_features.py

train:
python python/train_ridge.py
python python/train_tree.py

каскад
python python/train_cascade_models.py

go run main.go predict


2. Генерация графиков
python python/visualize_results.py --model ./export/model_ridge.json --data ./export/training_data.csv --output-dir ./export/figures  


# Матрица важности признаков (RandomForest)
python python/visualize_feature_importance.py --data export/training_data.csv --output-dir export/figures

# Корреляционная матрица
python python/visualize_correlation.py --data export/training_data.csv --output-dir export/figures

4. Запуск приложения
go run main.go predict --model export/model_ridge.json   # Ridge
go run main.go predict --model export/model_tree.json     # Tree