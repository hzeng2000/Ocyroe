"""Build training and validation prompts from Nemotron, CodeAlpaca, ShareGPT and UltraChat."""

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import unicodedata

from .common import digest, read_jsonl, record_sources, write_json, write_jsonl
from .benchmarks import SOURCES as EVALUATION_SOURCES, MATH_PREFIX, MATH_SUFFIX, AIME_PREFIX, AIME_SUFFIX, GPQA_PREFIX
from .training_sources import download_sources, first_user_prompt, read_records


def canonical(text):
    text = unicodedata.normalize('NFKC', text).casefold()
    text = re.sub(r'\\([nrt])(?![a-z])', lambda m: {'n': '\n', 'r': '\n', 't': ' '}[m[1]], text)
    return ' '.join(re.findall(r'\w+|[^\w\s]', re.sub(r'\\{2,}', lambda _: '\\', text)))


class EvaluationOverlap:
    def __init__(self, rows):
        self.exact = set()
        self.grams = []
        self.index = defaultdict(list)
        self.short = defaultdict(set)
        for row in rows:
            for text in row['turns']:
                if row['dataset'].startswith('MATH-'):
                    text = text.removeprefix(MATH_PREFIX).removesuffix(MATH_SUFFIX)
                elif row['dataset'].startswith('AIME-'):
                    text = text.removeprefix(AIME_PREFIX).removesuffix(AIME_SUFFIX)
                elif row['dataset'] == 'GPQA-Diamond':
                    text = text.removeprefix(GPQA_PREFIX).rsplit('\n\nA)', 1)[0]
                elif row['dataset'] == 'LiveCodeBench-v6':
                    text = text.removeprefix('### Question:\n').split('### Format:')[0]
                self.add(text)
                if row['dataset'] == 'Spec-Bench/rag':
                    self.add(text.strip().splitlines()[-1])
        self.index = {g: rows for g, rows in self.index.items() if len(rows) <= 32}

    def add(self, text):
        normalized = canonical(text)
        self.exact.add(normalized)
        grams = self.tokens(normalized)
        index = len(self.grams)
        self.grams.append(grams)
        for gram in grams:
            self.index[gram].append(index)
        words = re.findall(r'\w+', normalized)
        if 0 < len(words) < 14:
            width = min(3, len(words))
            for i in range(len(words) - width + 1):
                self.short[tuple(words[i:i + width])].add(normalized)

    @staticmethod
    def tokens(text):
        words = re.findall(r'\w+', text)
        return {tuple(words[i:i + 7]) for i in range(len(words) - 6)}

    def matches(self, text):
        text = canonical(text)
        if text in self.exact:
            return True
        words = re.findall(r'\w+', text)
        short = {other for width in (1, 2, 3) for i in range(len(words) - width + 1)
                 for other in self.short.get(tuple(words[i:i + width]), ())}
        if any(f' {other} ' in f' {text} ' for other in short):
            return True
        grams = self.tokens(text)
        candidates = {i for gram in grams for i in self.index.get(gram, [])}
        for i in candidates:
            other = self.grams[i]
            shorter = min(len(grams), len(other))
            if shorter >= 8 and len(grams & other) >= max(6, .8 * shorter):
                return True
        return False


def quotas(size, weights):
    total = sum(weights.values())
    exact = {group: size * weight / total for group, weight in weights.items()}
    result = {group: int(value) for group, value in exact.items()}
    order = sorted(weights, key=lambda group: (-(exact[group] - result[group]), group))
    for group in order[:size - sum(result.values())]:
        result[group] += 1
    return result


def rank(seed, sha):
    return hashlib.sha256(f'{seed}:{sha}'.encode()).hexdigest()


def select_prompts(sources, settings, evaluation_rows):
    """Normalize and deduplicate all inputs, then examine candidates in hash order."""
    weights = settings['weights']
    requested = {split: quotas(settings[field], weights)
                 for split, field in [('train', 'train_size'), ('valid', 'validation_size')]}
    audit = EvaluationOverlap(evaluation_rows)
    seen, pools, source_counts = set(), defaultdict(list), {}
    for name, source in sources.items():
        counts = Counter()
        for path in source['paths']:
            filename = path.relative_to(source['directory']).as_posix()
            for index, raw in enumerate(read_records(path)):
                counts['records'] += 1
                group = f'nemotron:{raw.get("category")}' if name == 'nemotron' else name
                if group not in weights:
                    counts['unselected_group'] += 1
                    continue
                text = first_user_prompt(raw)
                if text is None:
                    counts['missing_prompt'] += 1
                    continue
                sha = hashlib.sha256(canonical(text).encode()).hexdigest()
                if sha in seen:
                    counts['duplicate_prompt'] += 1
                    continue
                seen.add(sha)
                counts['unique_prompts'] += 1
                pools[group].append(dict(id=f'{name}:{sha}', group=group,
                    messages=[dict(role='user', content=text)], prompt_sha256=sha,
                    source_repo=source['provenance']['repository'],
                    source_revision=source['provenance']['revision'],
                    source_file=filename, source_row=index,
                    source_id=str(raw.get('id', raw.get('uuid', raw.get('prompt_id', index)))),
                    generation_seed=int(rank(settings['seed'], sha)[:8], 16) % (2**31)))
                if counts['records'] % 100000 == 0:
                    print(f'{name}: read {counts["records"]} records', flush=True)
        source_counts[name] = dict(counts)
        print(f'{name}: {dict(counts)}', flush=True)

    selected, group_counts = [], {}
    for group in weights:
        candidates = sorted(pools[group], key=lambda row: rank(settings['seed'], row['prompt_sha256']))
        counts = Counter(unique_prompts=len(candidates))
        needed = sum(q[group] for q in requested.values())
        accepted = 0
        for row in candidates:
            if accepted == needed:
                break
            counts['examined'] += 1
            if audit.matches(row['messages'][0]['content']):
                counts['evaluation_overlap'] += 1
                continue
            split = 'valid' if accepted < requested['valid'][group] else 'train'
            selected.append(dict(row, split=split))
            counts[split] += 1
            accepted += 1
        if accepted < needed:
            raise ValueError(f'{group}: only {accepted} eligible prompts, need {needed}; '
                             'reduce the requested size or change the recipe')
        counts['unexamined'] = len(candidates) - counts['examined']
        group_counts[group] = dict(counts)
        print(f'{group}: {dict(counts)}', flush=True)
    return selected, dict(sources=source_counts, groups=group_counts, requested=requested)


def prepare_training(root, cache, settings):
    root, cache = Path(root), Path(cache)
    directory = root / 'training'
    path = directory / 'manifest.json'
    if path.exists() and json.loads(path.read_text())['recipe'] != settings:
        raise ValueError('Training recipe changed; use a new output directory')
    evaluation_paths = [root / 'evaluation' / f'{name}.jsonl' for name in EVALUATION_SOURCES]
    missing = [path.stem for path in evaluation_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f'Prepare these datasets before training overlap filtering: {missing}')
    names = list(dict.fromkeys(group.split(':')[0] for group in settings['weights']))
    sources = download_sources(cache, names)
    swe_paths = sorted((root / 'evaluation/swe_trajectories').glob('*.json'))

    def evaluation_rows():
        for path in evaluation_paths:
            yield from read_jsonl(path)
        for path in swe_paths:
            messages = json.loads(path.read_text())['messages']
            prompt = next((m['content'] for m in messages if m['role'] == 'user'), None)
            if prompt:
                yield dict(dataset='SWE-bench', turns=[prompt])

    rows, counts = select_prompts(sources, settings, evaluation_rows())
    directory.mkdir(parents=True, exist_ok=True)
    manifest = dict(format='training-preparation-v3', recipe=settings,
        sources={name: source['provenance'] for name, source in sources.items()},
        evaluation_sources={str(p.relative_to(root / 'evaluation')): digest(p) for p in evaluation_paths + swe_paths},
        preparation_sources={p.name: digest(p) for p in [Path(__file__),
            Path(__file__).with_name('training_sources.py'), Path(__file__).with_name('common.py'),
            Path(__file__).with_name('benchmarks.py')]},
        counts=counts)
    path = directory / 'manifest.json'
    if path.exists() and (directory / 'prompts.jsonl').exists():
        previous = json.loads(path.read_text())
        previous.pop('files', None)
        if previous != manifest:
            raise ValueError('Generated training data already exist for another recipe; use a new output directory')
    prompts = directory / 'prompts.jsonl'
    write_jsonl(prompts, rows)
    manifest['files'] = {prompts.name: digest(prompts)}
    write_json(path, manifest)
    record_sources(root, 'training', manifest['sources'], [prompts, path],
        train=settings['train_size'], valid=settings['validation_size'])
    return rows
