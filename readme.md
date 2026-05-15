seed -> prepare -> train -> predict


2. Генерация графиков
python visualize_results.py --model ../export/model_coeffs.json --data ../export/training_data.csv --output-dir ../export/figures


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
go run main.go predict --model export/model_coeffs.json   # Ridge
go run main.go predict --model export/tree_model.json     # Tree