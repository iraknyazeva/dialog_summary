import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import click
import pandas as pd
import yaml
from dotenv import load_dotenv
from groq import Groq
from tqdm import tqdm

load_dotenv()

client = Groq(api_key=os.getenv('GROQ_API_KEY'))

# шаблон промпта для судьи 
JUDGE_PROMPT_TEMPLATE = '''You are an expert evaluator of dialogue summaries.

Dialogue:
{dialogue}

Reference summary (gold):
{reference}

Model summary:
{prediction}

Evaluate the Model summary on a scale from 1 to 5 (integers only) for each criterion:
- Faithfulness: no hallucinations, only facts from the dialogue
- Completeness: covers the main points and outcome
- Conciseness: short (1-2 sentences), no fluff
- Fluency: natural and grammatically correct English

Then give an Overall score from 1 to 5.

Reply strictly in this format (nothing else):
Faithfulness: X
Completeness: X
Conciseness: X
Fluency: X
Overall: X
Comment: one short sentence
'''


def build_judge_prompt(dialogue: str, reference: str, prediction: str) -> str:
    # собираем промпт 
    return JUDGE_PROMPT_TEMPLATE.format(
        dialogue=dialogue,
        reference=reference,
        prediction=prediction,
    )


def parse_scores(text: str) -> dict:
    # достаем числовые оценки судьи + комментарий 
    scores = {}
    for key in ['Faithfulness', 'Completeness', 'Conciseness', 'Fluency', 'Overall']:
        match = re.search(rf'{key}:\s*(\d)', text)
        scores[key] = int(match.group(1)) if match else None
    comment_match = re.search(r'Comment:\s*(.+)', text, re.DOTALL)
    scores['Comment'] = comment_match.group(1).strip() if comment_match else ''
    return scores


@click.command()
@click.option('--input', required=True, type=click.Path(exists=True))
@click.option('--output', required=True, type=click.Path())
def main(input, output):
    # загрузка настроек судьи  
    with open('configs/llm_as_judge.yaml') as f:
        cfg = yaml.safe_load(f)

    model = cfg['model']
    temperature = cfg['temperature']
    max_tokens = cfg['max_tokens']

    # читаем данные, ограничила до 250, потому что больше из лимита вылетает 
    df = pd.read_csv(input).head(250)

    results = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc='Judging'):
        prompt = build_judge_prompt(
            dialogue=row['dialogue'],
            reference=row['summary'],
            prediction=row['prediction'],
        )

        try:
            # запрос к модели-судье 
            response = client.chat.completions.create(
                model=model,
                messages=[{'role': 'user', 'content': prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            raw = response.choices[0].message.content
            scores = parse_scores(raw)
        except Exception as e:
            # при ошибке записываем None и продолжаем 
            print(f'Error: {e}')
            scores = {k: None for k in ['Faithfulness', 'Completeness', 'Conciseness', 'Fluency', 'Overall', 'Comment']}
            raw = str(e)

        results.append({
            'dialogue': row['dialogue'],
            'reference': row['summary'],
            'prediction': row['prediction'],
            **scores,
            'raw_response': raw,
        })

    # сохранение результата 
    result_df = pd.DataFrame(results)
    result_df.to_csv(output, index=False)

    # подсчет средних оценок 
    print('Средние оценки')
    for col in ['Faithfulness', 'Completeness', 'Conciseness', 'Fluency', 'Overall']:
        mean_score = result_df[col].mean()
        print(f'{col}: {mean_score:.2f}')


if __name__ == '__main__':
    main()
