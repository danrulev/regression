1. Пайплайн
seed -> prepare -> train -> predict

go run main.go seed
go run main.go prepare

2. Анализ параметров 
python python/analyze_features.py

train:
python python/train_ridge.py
python python/train_tree.py

каскад
python python/train_cascade_models.py

go run main.go predict


2. Генерация графиков
python python/visualize_results.py --model ./export/model_ridge.json --data ./export/training_data.csv --output-dir ./export/figures  


3. Генерирует корреляционную матрицу признаков с группировкой по физическому смыслу
# Базовый запуск
python visualize_correlation.py \
  --data ../export/training_data.csv \
  --output-dir ../export/figures

# С фильтрацией по признакам модели и экспортом в PDF
python visualize_correlation.py \
  --data ../export/training_data.csv \
  --model-params ../export/norm_params.json \
  --format pdf \
  --output-dir ../export/figures

# Без аннотаций (для чистого визуала в статье)
python visualize_correlation.py --no-annotate

4. Запуск приложения
go run main.go predict --model export/model_ridge.json   # Ridge
go run main.go predict --model export/model_tree.json     # Tree