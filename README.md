# PlantAdvisor

Русскоязычный помощник по уходу за комнатными растениями и разбору симптомов. В проекте сравниваются исходная `Qwen2.5-3B-Instruct` и модель после QLoRA на синтетических диалогах. Обучение и оценка выполнены в Google Colab на NVIDIA T4.

[Отчёт PDF](docs/report_rk1.pdf) · [Артефакты](docs/ARTIFACTS.md) · [Запуск](README_DATASET.md)

## Ноутбуки

| Файл | Содержание |
|---|---|
| [01_baseline_and_judge.ipynb](notebooks/01_baseline_and_judge.ipynb) | Исходная модель, 30 ответов, автоматическая проверка и модель-судья |
| [02_dataset.ipynb](notebooks/02_dataset.ipynb) | Подготовка и проверка обучающих данных |
| [03_training_and_evaluation.ipynb](notebooks/03_training_and_evaluation.ipynb) | Выполненное обучение, ответы, оценки, таблицы и графики |
| [04_preference_dataset.ipynb](notebooks/04_preference_dataset.ipynb) | Генерация дополнительных пар ответов SFT для preference-датасета |
| [05_dpo_and_evaluation.ipynb](notebooks/05_dpo_and_evaluation.ipynb) | Воспроизведение DPO и подбора параметров |
| [06_model_comparison.ipynb](notebooks/06_model_comparison.ipynb) | Ответы выбранной DPO-модели и сравнение с SFT без повторного обучения |

## Результаты

| Показатель | Baseline | После SFT |
|---|---:|---:|
| Format Pass Rate, 30 вопросов | 73,3% | 100,0% |
| Корректность, 29 пар | 4,414 | 4,276 |
| Применимость, 29 пар | 4,000 | 3,586 |
| Диагностическое рассуждение, 14 пар | 3,357 | 3,000 |

Метрики рассчитаны по [парным оценкам](results/evaluation/qlora_dataset_v3_recovery/paired_judge_scores.csv). Структура ответа улучшилась, а содержательные оценки снизились. FPR проверяет разделы ответа; содержание оценивает `Qwen2.5-7B-Instruct`. Вопрос `q20` baseline исключён из пар после трёх попыток получить валидный JSON.

## Запуск в Colab

1. [Откройте ноутбук обучения](https://colab.research.google.com/github/Batyaoftheyear/plant-advisor/blob/main/notebooks/03_training_and_evaluation.ipynb), выберите GPU T4 и выполните ячейки по порядку.
2. Разрешите подключение Google Drive. Код и входные файлы загрузятся из GitHub с проверкой SHA-256; токены и ручная загрузка JSONL не требуются.
3. Сохраните ZIP после обучения и полный ZIP после оценки. Локальный диск Colab временный.

[Готовый адаптер и результаты](https://github.com/Batyaoftheyear/plant-advisor/releases/tag/stage1-v3-reproduction) доступны в GitHub Releases. [Подробная инструкция](README_DATASET.md).

## Данные и метод

Набор содержит 400 диалогов: 360 train и 40 validation, по 200 задач ухода и диагностики. Представлены 25 растений и 141 семейство сценариев. Семейства train (132) и validation (9) не пересекаются; 30 контрольных вопросов исключены из обучения.

QLoRA: NF4, `r=16`, `alpha=32`, dropout `0.10`, 2 эпохи, LR `3e-5`, эффективный batch size 8. Loss рассчитывается только по токенам ответа. Выбран шаг 90 с минимальным `eval_loss=1.3437583446502686`.

[Карточка датасета](DATASET_CARD.md) описывает состав, происхождение и ограничения. Синтетические данные и оценки судьи не прошли полную независимую предметную экспертизу.

## Структура и проверки

- `notebooks/` — baseline, данные, обучение, оценка и сбор предпочтений.
- `data/v3/` — обучающие JSONL, метаданные, источники и манифест; контрольные вопросы — `data/eval_questions.jsonl`.
- [data/preferences/](data/preferences/) — вопросы, параметры генерации и протокол разметки для DPO.
- `results/` — ответы, оценки, аудиты, журналы и графики; материалы экспериментов сохранены в своих каталогах.
- `scripts/` — сборка, синхронизация, экспорт и проверка данных.
- `docs/` — PDF и указатель подтверждающих материалов.

Скрипты для воспроизведения:

| Скрипт | Назначение |
|---|---|
| `build_sft_v3.py` | Сборка данных из сценариев и профилей растений; указан в PDF |
| `audit_sft_v3.py` | Проверка схемы, уникальности и разделения выборок |
| `sync_colab_data.py` | Загрузка проверенных входных файлов в Colab |
| `update_v3_manifest.py` | Пересчёт контрольных сумм после намеренного изменения данных |
| `export_submission_artifacts.py` | Сохранение весов, конфигураций, логов и оценок из Colab |
| `prepare_preferences.py` | Сбор ответов SFT и экспорт проверенных preference-пар |
| `run_dpo.py` | Подбор параметров DPO, обучение, сравнение с SFT и экспорт артефактов |

```bash
python scripts/audit_sft_v3.py
python scripts/sync_colab_data.py --project-root . --verify-local
```

Крупные веса доступны через Releases; локальные архивы, кеши и checkpoints исключены из Git.

## Выравнивание предпочтений

Preference-датасет содержит **177 пар: 141 train и 36 validation**. Из 344 завершённых пар SFT методом LLM-as-judge приняты 177, ещё 167 исключены. Исходные ответы, объяснения выбора и отдельный кандидат без пары сохранены. [Данные и протокол](data/preferences/README.md).

DPO выполнено на T4. Из четырёх запланированных комбинаций завершены три, по три эпохи и 54 шага каждая. Четвёртый вариант не включён в выбор из-за вычислительного лимита.

| Beta | Learning rate | Validation loss | Macro preference accuracy |
|---|---:|---:|---:|
| **0,1** | **5e-6** | 0,6580 | **65,18%** |
| 0,1 | 1e-5 | 0,6439 | 63,39% |
| 0,2 | 5e-6 | 0,6478 | 63,39% |

Выбран первый вариант по macro accuracy с равными весами ухода и диагностики. Micro accuracy — 66,67% (24/36 пар). Преимущество над другими вариантами соответствует одному примеру ухода; для диагностики во всех трёх вариантах — 5/8 пар. Это оценка предпочтений на validation; доля побед DPO над SFT на контрольных вопросах ещё не рассчитана.

[Веса и исходный архив](https://github.com/Batyaoftheyear/plant-advisor/releases/tag/rk2-dpo) · [Кривые обучения](results/dpo/preference_alignment/training_curves.png) · [Таблица подбора](results/dpo/preference_alignment/sweep_summary.csv) · [Решение о выборе](results/dpo/preference_alignment/selection_decision.json).

Для генерации ответов откройте [ноутбук 06 в Colab](https://colab.research.google.com/github/Batyaoftheyear/plant-advisor/blob/main/notebooks/06_model_comparison.ipynb), выберите T4 и выполните ячейки. Опубликованный адаптер и данные загрузятся автоматически. По умолчанию выполняются 30 DPO-ответов, Format Pass Rate и подготовка пар для содержательного оценивания; архив скачивается на компьютер. Дополнительный локальный судья Qwen2.5-7B-Instruct включается флагом `RUN_LOCAL_JUDGE=True` и требует больше времени GPU.
Для запуска только оставшейся комбинации beta=0,2 и learning rate=1e-5 откройте [ноутбук 05 в Colab](https://colab.research.google.com/github/Batyaoftheyear/plant-advisor/blob/main/notebooks/05_dpo_and_evaluation.ipynb) с T4. По умолчанию задано `RUN_ONLY_FOURTH=True`: данные и SFT-адаптер скачиваются автоматически, обучение сохраняется в отдельной папке Drive `results/dpo/fourth_trial/`, готовый архив — `plant_advisor_dpo_fourth_trial.zip`. Поддерживается запуск с нового Google-аккаунта без переноса прежнего Drive. После получения этого результата общий выбор по validation выполняется до тестовой оценки; ноутбук 06 пока использует опубликованную модель, выбранную из трёх завершённых вариантов.
