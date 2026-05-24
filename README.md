# UFC Predictor (`predicts_machine`)

Система прогнозирования исходов боёв UFC: вероятности победы, сравнение с линией букмекера, графики для демо и видео.

> **Дисклеймер:** исследовательский инструмент, не совет по ставкам.

## Быстрый старт

```powershell
cd path\to\predicts_machine
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
python -m playwright install chromium
```

### Данные

1. **Kaggle (рекомендуется):** скачайте CSV (например `ufc-master.csv` с колонками `R_fighter`, `B_fighter`, `Date`, `Winner`) в `data/raw/`.
2. **Демо без Kaggle:** скрипт обучения сам создаст `data/raw/ufc_sample.csv`.
3. **UFCStats backfill (2021–2026):** можно добрать завершённые бои локальным скрапером без ручной сборки CSV.

```powershell
python scripts\scrape_ufcstats_backfill.py --since-date 2021-03-21 --end-year 2026
```

### Обучение

```powershell
python scripts\train_model.py
```

Результаты: `data/processed/`, `data/models/`, графики в `outputs/training/`.

### Интерфейс

```powershell
streamlit run app\streamlit_app.py
```

### Быстрая проверка

```powershell
python scripts\smoke_test.py
```

### Ручное обновление и переобучение

Одна команда для цикла `scrape -> ETL -> train -> smoke test`:

```powershell
python scripts\retrain.py --since-date 2021-03-21 --end-year 2026
```

Полезные флаги:

- `--skip-scrape` — если CSV уже обновлены
- `--skip-fighter-profiles` — быстрее, но новые бойцы могут остаться без роста/рича/возраста
- `--limit-events 5` — smoke-run на нескольких ивентах
- `--headful` — открыть браузер, если надо дебажить скрапер

### Графики для видео (вертикаль 1080×1920)

```powershell
python scripts\export_plots_for_video.py
```

## Структура

- `src/etl` — загрузка и очистка CSV
- `src/scrape` — browser-backed scraper для `ufcstats.com`
- `src/features` — Elo, 24 разностных признака, point-in-time
- `src/train` — LightGBM, walk-forward, калибровка
- `src/predict` — инференс
- `src/viz` — отчёты по обучению и бою
- `app/streamlit_app.py` — UI (RU/EN)
- `docs/GLOSSARY.md` — термины для озвучки

## Метрики

Основная — **log loss** на отложенных годах (walk-forward). Дополнительно: Brier, калибровочная кривая, сравнение с Elo.

## Итерации

1. Один раз положить Kaggle-бэкап в `data/raw/`.
2. Добирать новые completed fights через `python scripts\scrape_ufcstats_backfill.py`.
3. Обновлять модель через `python scripts\retrain.py`.
4. Смотреть `outputs/training/` и подкручивать `config.yaml`.
