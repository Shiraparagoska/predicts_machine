# UFC Predictor (`predicts_machine`)

Система прогнозирования исходов боёв UFC: вероятности победы, сравнение с линией букмекера, графики для демо и видео.

> **Дисклеймер:** исследовательский инструмент, не совет по ставкам.

## Быстрый старт

```powershell
cd c:\Users\MetyashovVA\Desktop\predicts_machine
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

### Данные

1. **Kaggle (рекомендуется):** скачайте CSV (например `ufc-master.csv` с колонками `R_fighter`, `B_fighter`, `Date`, `Winner`) в `data/raw/`.
2. **Демо без Kaggle:** скрипт обучения сам создаст `data/raw/ufc_sample.csv`.

### Обучение

```powershell
python scripts\train_model.py
```

Результаты: `data/processed/`, `data/models/`, графики в `outputs/training/`.

### Интерфейс

```powershell
streamlit run app\streamlit_app.py
```

### Графики для видео (вертикаль 1080×1920)

```powershell
python scripts\export_plots_for_video.py
```

## Структура

- `src/etl` — загрузка и очистка CSV
- `src/features` — Elo, 24 разностных признака, point-in-time
- `src/train` — LightGBM, walk-forward, калибровка
- `src/predict` — инференс
- `src/viz` — отчёты по обучению и бою
- `app/streamlit_app.py` — UI (RU/EN)
- `docs/GLOSSARY.md` — термины для озвучки

## Метрики

Основная — **log loss** на отложенных годах (walk-forward). Дополнительно: Brier, калибровочная кривая, сравнение с Elo.

## Итерации

1. Положить реальный Kaggle-датасет → переобучить.
2. Смотреть `outputs/training/` и подкручивать `config.yaml`.
3. Разбирать конкретные бои в `notebooks/`.
