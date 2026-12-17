# PlantAdvisor — материалы итогового проекта

Автор: Боботов Антон.

1. **Код и инструкция по запуску:** [репозиторий](https://github.com/Batyaoftheyear/plant-advisor), [README](https://github.com/Batyaoftheyear/plant-advisor/blob/main/README.md), [ноутбук RAG и демонстрации на T4](https://colab.research.google.com/github/Batyaoftheyear/plant-advisor/blob/main/notebooks/07_rag_and_demo.ipynb).
2. **Финальные веса:** [SFT LoRA-адаптер и токенизатор](https://github.com/Batyaoftheyear/plant-advisor/releases/tag/stage1-v3-reproduction), [прямой архив](https://github.com/Batyaoftheyear/plant-advisor/releases/download/stage1-v3-reproduction/plant_advisor_v3_reproduction_complete.zip). Базовая модель — Qwen/Qwen2.5-3B-Instruct, ревизия `aa8e72537993ba99e69dfaafa59ed015b17504d1`. В финальной системе используется этот SFT-адаптер со справочным поиском.
3. **Финальные данные:** [SFT train.jsonl](https://github.com/Batyaoftheyear/plant-advisor/blob/main/data/v3/train.jsonl), [SFT validation.jsonl](https://github.com/Batyaoftheyear/plant-advisor/blob/main/data/v3/validation.jsonl), [справочная база RAG](https://github.com/Batyaoftheyear/plant-advisor/blob/main/data/rag/knowledge.jsonl), [источники и конфигурации](https://github.com/Batyaoftheyear/plant-advisor/tree/main/data/rag). Данные этапа DPO: [preference JSONL](https://github.com/Batyaoftheyear/plant-advisor/tree/main/data/preferences).
4. **Презентация:** [PDF, 9 слайдов](https://github.com/Batyaoftheyear/plant-advisor/blob/main/docs/presentation_final.pdf).

Результаты экспериментов RAG: [первая проверка на 12 вопросах](https://github.com/Batyaoftheyear/plant-advisor/tree/main/results/rag/evaluation), [после доработки на 6 новых вопросах](https://github.com/Batyaoftheyear/plant-advisor/tree/main/results/rag/final_evaluation). Сохранены исходные ответы, попытки, оценки, метрики и параметры запусков.

Живая демонстрация запускается в последней ячейке ноутбука 07 после подключения T4. [HTML с сохранёнными ответами](https://github.com/Batyaoftheyear/plant-advisor/blob/main/docs/demo_saved_answers.html) можно скачать и открыть локально для просмотра результатов.
