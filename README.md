# Dialogue Summarization 

Сравнение extractive baseline, few-shot LLM и LoRA fine-tuning на модели Qwen2.5-0.5B-Instruct.

## структура проекта

```
dialog_summary/
├── configs/                    # конфиги загрузки данных и всех экспериментов
│   ├── baseline_llm.yaml     
│   ├── data.yaml
│   ├── lora_finetuning.yaml
│   └── llm_as_judge.yaml
├── scripts/
│   ├── baseline.py             # baseline first + last без моделей
│   ├── baseline_llm.py         # инференс LLM без дообучения
│   ├── lora_finetuning.py      # LoRA finetuning 
│   ├── lora_evaluate.py        # инференс после LoRA 
│   └── llm_as_judge.py         # запуск оценки llm-as-a-judge для baseline LLM, LoRA
├── src/
│   ├── evaluate/
│       ├── compute_metrics.py  # подсчет автоматических метрик
│   ├── utils/
│       ├── seed.py             # фиксация seed 
├── models/                
├── .env                        # GROQ_API_KEY
├── requirements.txt
└── README.md
```

## Установка

```bash
pip install -r requirements.txt
```

## Данные

Датасет DialogSum (https://www.kaggle.com/datasets/marawanxmamdouh/dialogsum). Файлы `train.csv`, `validation.csv`, `test.csv` — в корень проекта.
LoRA адаптер (https://drive.google.com/drive/folders/1oY-_VXiJ5qjuUXfAvlfMWJrCuccnaWOp?usp=sharing) в папку models.

## Запуск

### 1. baseline (без ML)
```bash
python scripts/baseline.py
```

### 2. baseline LLM (2-shot)
```bash
python scripts/baseline_llm.py
```

### 3. LoRA fine-tuning
```bash
python scripts/lora_finetuning.py
```
в W&B зарегистрироваться не получилось, с разных почт/через гитхаб пробовала. в конце выкидывал просто
Так что логи обучения через **TensorBoard** можно посмотреть 

в терминале

```bash
tensorboard --logdir models/lora_adapter/runs --port 6006
```
или в Colab:

```
%load_ext tensorboard
%tensorboard --logdir models/lora_adapter/runs
```
### 4. Автоматические метрики для LoRA
```bash
python scripts/lora_evaluate.py
```

### 5. llm-as-a-judge
Создай `.env`:
```env
GROQ_API_KEY=your_key
```

#### для baseline LLM
```bash
python scripts/llm_as_judge.py --input predictions_baseline.csv --output judge_results_baseline.csv
```

#### для  LoRA
```bash
python scripts/llm_as_judge.py --input predictions_lora.csv --output judge_results_lora.csv
```
## Результаты

### Автоматические метрики

| Метод                        | BLEU  | ROUGE-1 | ROUGE-2 | ROUGE-L |
|:-----------------------------|:-----:|:-------:|:-------:|:-------:|
| Baseline без ML (first+last) | 6.52  | 21.72   | 4.20    | 18.32   |
| Baseline LLM (2-shot)        | 10.57 | 33.72   | 10.27   | 26.62   |
| **LoRA (2-shot)**            | **14.11** | **38.28** | **12.69** | **30.34** |

### LLM-as-a-judge (qwen/qwen3.8-27b)

| Критерий       | Baseline LLM | LoRA   | 
|:---------------|:------------:|:------:|
| Faithfulness   | 2.77         | 3.30   | 
| Completeness   | 2.34         | 2.96   | 
| Conciseness    | 4.62         | 4.63   | 
| Fluency        | 4.82         | 4.70   | 
| **Overall**    | **2.40**     | **2.98** | 


### Ручная оценка примеров

**Пример 1 (диктовка):**
- Baseline LLM: полностью мимо - написал, что Ms. Dawson просит кого-то взять диктовку, хотя на самом деле её просят.
- LoRA: ближе к сути («Ms. Dawson will take a dictation... memo will be distributed»). Основную мысль улавливает, но тоже немного путается в ролях.

**Пример 2 (пробки и общественный транспорт):**
- Baseline LLM: слишком общий и неточный («#Person1# is frustrated with #Person2#, who is considering taking public transport»).
- LoRA: лучше передаёт суть предложения перейти на общественный транспорт, но ошибается в финальном решении (#Person2# на самом деле соглашается бросить машину).

**Общий вывод по ручной проверке:**  
LoRA заметно лучше baseline: меньше грубых ошибок в ролях и лучше понимает основную тему. Но обе модели часто пропускают важные детали и иногда искажают итог диалога. В целом ручная оценка совпадает с LLM-as-a-judge.

## 6. Выводы

### Улучшил ли LoRA качество?
Да. По всем метрикам есть прирост относительно обоих baseline.  
По сравнению с LLM baseline: BLEU +3.54, ROUGE-1 +4.56, ROUGE-L +3.72.  
По оценке судьи Overall вырос с 2.40 до 2.98. Модель стала лучше передавать содержание диалога, при этом краткость и беглость остались на высоком уровне (может стоит попробовать увелечить max_seq_length).

### Какая модель / версия лучшая по quality и speed?
- ожидаемо лучшие результаты по качеству у LoRA. на дообучение нужно время, конечно, но прирост качества стоит того. 

### Совпадают ли BLEU / ROUGE с субъективным качеством?
Если смотреть автоматические метрики для разных подходов относительно друг друга, то да. То есть правильно показывают в сравнении, где лучше/хуже качество. Но просто смотреть на число условного BLEU как будто малоинформативно 

### Как ещё можно улучшить решение?
- Сначала пробовала с zero-shot промтом в baseline LLM, LoRA. и качество заметно улучшилось, когда переделала на 2-shot. Так что попробовать другие виды промптинга (например, Chain‑of‑Thought).
- Попробовать QLoRA с большим рангом.
- Улучшить пост-обработку (контроль длины, фильтрация повторов и тд).


