"""Download and normalize MATH, AIME, GPQA, LiveCodeBench and Spec-Bench."""

import csv
import random

from .common import download, read_jsonl, record_sources, write_jsonl

SOURCES = {
    'math-500': ('HuggingFaceH4/MATH-500', '6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be'),
    'aime-2024': ('HuggingFaceH4/aime_2024', '2fe88a2f1091d5048c0f36abc874fb997b3dd99a'),
    'aime-2025': ('opencompass/AIME2025', 'a6ad95f611d72cf628a80b58bd0432ef6638f958'),
    'gpqa-diamond': ('Idavidrein/gpqa', '633f5ee89ab8ad4522a9f850766b73f62147ffdd'),
    'livecodebench-v6': ('livecodebench/code_generation_lite', '0fe84c3912ea0c4d4a78037083943e8f0c4dd505'),
    'spec-bench': ('hemingkx/Spec-Bench', 'fd2c1cd7d2201ef71db4c5f4e455008f017967bf'),
}
MATH_PREFIX = 'Solve the following math problem step by step. The last line of your response should be of the form Answer: $ANSWER (without quotes) where $ANSWER is the answer to the problem.\n\n'
MATH_SUFFIX = '\n\nRemember to put your answer on its own line after "Answer:", and you do not need to use a \\boxed command.'
AIME_PREFIX = 'Solve the following AIME (American Invitational Mathematics Examination) problem step by step. The last line of your response should be of the form Answer: $ANSWER (without quotes) where $ANSWER is the answer to the problem.\n\nNote: AIME answers are always integers from 000 to 999 (inclusive). If you get a non-integer answer, you likely made a computational error.\n\n'
AIME_SUFFIX = '\n\nRemember to put your answer on its own line after "Answer:", and express your answer as an integer from 000 to 999.'
GPQA_PREFIX = "Answer the following multiple choice question. The last line of your response should be of the following format: 'Answer: $LETTER' (without quotes) where LETTER is one of ABCD. Think step by step before answering.\n\n"
CODE_SYSTEM = 'You are an expert Python programmer. You will be given a question (problem specification) and will generate a correct Python program that matches the specification and passes all tests.'
CODE_STDIN = 'Read the inputs from stdin solve the problem and write the answer to stdout (do not directly test on the sample inputs). Enclose your code within delimiters as follows. Ensure that when the python program runs, it reads the inputs, runs the algorithm and writes output to STDOUT.\n```python\n# YOUR CODE HERE\n```'


def question_row(dataset, ident, messages, metadata, reference=None, turns=None):
    return dict(id=f'{dataset}:{ident}', sample_id=str(ident), dataset=dataset,
                messages=messages, turns=turns or [m['content'] for m in messages if m['role'] == 'user'],
                metadata=metadata, reference=reference)


def normalize(name, records):
    repo, revision = SOURCES[name]
    rng = random.Random(0)
    output = []
    for index, row in enumerate(records):
        meta = dict(subset=name, source=repo, source_revision=revision)
        messages = None
        if name == 'math-500':
            dataset, ident = 'MATH-500', row['unique_id']
            prompt, answer = MATH_PREFIX + row['problem'] + MATH_SUFFIX, row['answer']
            meta.update(subject=row['subject'], level=row['level'])
        elif name.startswith('aime-'):
            dataset = name.upper()
            part = row.get('_part')
            ident = f'{name}-{part.lower()}-{row["_index"] + 1:02d}' if part else f'{name}-{index + 1:02d}'
            prompt = AIME_PREFIX + row.get('problem', row.get('question')) + AIME_SUFFIX
            answer = str(row['answer'])
            meta.update(exam_part=part) if part else meta.update(source_id=row['id'])
        elif name == 'gpqa-diamond':
            dataset, ident = 'GPQA-Diamond', row['Record ID']
            choices = [row['Correct Answer']] + [row[f'Incorrect Answer {i}'] for i in range(1, 4)]
            order = rng.sample(range(4), 4)
            prompt = GPQA_PREFIX + row['Question'] + '\n\n' + '\n'.join(f'{letter}) {choices[i]}' for letter, i in zip('ABCD', order))
            answer = 'ABCD'[order.index(0)]
            meta.update(choice_permutation=order, domain=row.get('High-level domain'), subdomain=row.get('Subdomain'))
        elif name == 'livecodebench-v6':
            dataset, ident, answer = 'LiveCodeBench-v6', row['question_id'], None
            starter = row.get('starter_code')
            format_text = ('You will use the following starter code to write the solution to the problem and enclose your code within delimiters.\n```python\n' + starter + '\n```') if starter else CODE_STDIN
            prompt = '### Question:\n' + row['question_content'] + '\n\n### Format: ' + format_text + '\n\n### Answer: (use the provided format with backticks)\n\n'
            messages = [dict(role='system', content=CODE_SYSTEM), dict(role='user', content=prompt)]
            meta.update(release='release_v6', title=row['question_title'], platform=row['platform'],
                        contest_id=str(row['contest_id']), contest_date=row['contest_date'], difficulty=row['difficulty'])
        else:
            subset = row['_subset']
            output.append(question_row('Spec-Bench/' + subset, str(row['question_id']),
                [dict(role='user', content=row['turns'][0])],
                dict(subset=subset, category=row['category'], source=repo, source_commit=revision), turns=row['turns']))
            continue
        output.append(question_row(dataset, ident, messages or [dict(role='user', content=prompt)], meta, answer))
    return output


def prepare_benchmark(root, cache, name):
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download

    repo, revision = SOURCES[name]
    if name in ('math-500', 'aime-2024'):
        records = load_dataset(repo, revision=revision, split='test' if name == 'math-500' else 'train', cache_dir=str(cache / 'datasets'))
    elif name == 'aime-2025':
        records = [dict(row, _part=part, _index=i) for part in ['I', 'II']
            for i, row in enumerate(load_dataset(repo, 'AIME2025-' + part, revision=revision, split='test', cache_dir=str(cache / 'datasets')))]
    elif name == 'gpqa-diamond':
        path = hf_hub_download(repo, 'gpqa_diamond.csv', repo_type='dataset', revision=revision, cache_dir=cache / 'huggingface')
        with open(path) as stream:
            records = list(csv.DictReader(stream))
    elif name == 'livecodebench-v6':
        records = []
        for filename in ['test.jsonl'] + [f'test{i}.jsonl' for i in range(2, 7)]:
            path = hf_hub_download(repo, filename, repo_type='dataset', revision=revision, cache_dir=cache / 'huggingface')
            records.extend(read_jsonl(path))
    else:
        path = download(f'https://raw.githubusercontent.com/{repo}/{revision}/data/spec_bench/question.jsonl', cache / 'spec-bench/question.jsonl')
        grouped = {subset: [] for subset in ['mt-bench', 'translation', 'summarization', 'qa', 'math-reasoning', 'rag']}
        for row in read_jsonl(path):
            category = row['category'].replace('_', '-')
            subset = category if category in grouped else 'mt-bench'
            grouped[subset].append(dict(row, _subset=subset))
        records = [row for group in grouped.values() for row in group]
    questions = normalize(name, records)
    if len({r['id'] for r in questions}) != len(questions):
        raise ValueError(f'Duplicate question IDs in {name}')
    path = root / 'evaluation' / f'{name}.jsonl'
    write_jsonl(path, questions)
    record_sources(root, name, dict(repository=repo, revision=revision), [path],
        questions=len(questions), calls=sum(len(r['turns']) for r in questions))
    return questions
