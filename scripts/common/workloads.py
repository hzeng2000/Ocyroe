"""Encode benchmark prompts and recorded agent histories."""

from collections import Counter
import copy
from functools import lru_cache
import importlib.util
import json
from pathlib import Path
import re

from ocyroe.io import digest, read_jsonl


def repetition(text):
    # Count ASCII words and individual non-ASCII letters or numbers.
    words = re.findall(r"[a-z0-9]+|[^\W_]", text.lower())
    grams = Counter(tuple(words[i:i + 12]) for i in range(max(0, len(words) - 11)))
    recurrent = {g for g, n in grams.items() if n >= 4}
    covered = set()
    for i in range(max(0, len(words) - 11)):
        if tuple(words[i:i + 12]) in recurrent:
            covered.update(range(i, i + 12))
    coverage = len(covered) / len(words) if words else 0.0
    # Word tokenization misses long punctuation and whitespace loops.
    nonword_loop = any(len(match.group()) >= 80 for match in
                      re.finditer(r'([\W_]{1,16}?)\1{4,}', text))
    return dict(long_span_loop=bool(nonword_loop or (len(words) >= 80 and recurrent and coverage >= .3)),
                words=len(words), repeated_12gram_max=max(grams.values(), default=0),
                coverage=coverage)


class Workloads:
    def __init__(self, config):
        from transformers import AutoTokenizer

        self.config = config
        model = Path(config["server"]["model_path"])
        self.tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
        self.encoding = None
        if (model / "encoding/encoding.py").is_file():
            spec = importlib.util.spec_from_file_location("deepseek_encoding", model / "encoding/encoding.py")
            self.encoding = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(self.encoding)

    def encoding_manifest(self):
        model = Path(self.config['server']['model_path'])
        files = [model / name for name in ['config.json', 'tokenizer.json', 'tokenizer_config.json',
            'special_tokens_map.json', 'added_tokens.json', 'tokenizer.model', 'vocab.json',
            'merges.txt', 'chat_template.jinja']]
        files += sorted((model / 'encoding').glob('*.py'))
        files += sorted((model / 'chat_templates').glob('*.jinja'))
        return dict(model=model.name, format='deepseek' if self.encoding else 'chat-template',
            files={str(p.relative_to(model)): digest(p) for p in files if p.is_file()},
            thinking=self.config['workload']['thinking'],
            reasoning_effort=self.config['workload'].get('reasoning_effort'))

    @lru_cache(maxsize=2)
    def trajectory(self, filename, sha256):
        path = Path(filename)
        if digest(path) != sha256:
            raise ValueError(f"Changed SWE trajectory: {path}")
        return json.loads(path.read_text())["messages"]

    def messages(self, row):
        if row.get("kind") == "code_agent":
            history = self.trajectory(row['_trajectory_file'], row["source_sha256"])[:row["message_index"]]
            return [{k: v for k, v in m.items()
                     if k in {"role", "content", "tool_calls", "reasoning_content", "name", "tool_call_id"}}
                    for m in history]
        return copy.deepcopy(row["messages"])

    def encode(self, messages, tools=None):
        messages = copy.deepcopy(messages)
        if self.encoding is None:
            return self.tokenizer.apply_chat_template(messages, tools=tools, tokenize=True,
                add_generation_prompt=True, return_dict=False,
                enable_thinking=self.config['workload']['thinking'])
        if tools:
            if messages[0]["role"] != "system":
                messages.insert(0, dict(role="system", content=""))
            messages[0]["tools"] = tools
        prompt = self.encoding.encode_messages(
            messages,
            thinking_mode="thinking" if self.config["workload"]["thinking"] else "chat",
            reasoning_effort=self.config["workload"].get("reasoning_effort"),
        )
        return self.tokenizer.encode(prompt, add_special_tokens=False)

    def token_ids(self, row, messages=None):
        return self.encode(messages if messages is not None else self.messages(row), row.get("tools"))

class EvaluationInputs(Workloads):
    """Load selected JSONL files, preserving conversations and recorded sessions."""

    def __init__(self, config, paths):
        super().__init__(config)
        self.files = paths
        selected = []
        for path in paths:
            for row in read_jsonl(path):
                if row.get('kind') == 'code_agent':
                    row['_trajectory_file'] = str(path.parent / 'swe_trajectories' / Path(row['source_file']).name)
                selected.append(row)
        if not selected:
            raise ValueError('No evaluation records selected')
        if len({row['id'] for row in selected}) != len(selected):
            raise ValueError('Evaluation record IDs must be unique across the selected files')
        self.groups = {}
        for row in selected:
            group = 'sessions' if row.get('kind') == 'code_agent' else 'prompts'
            self.groups.setdefault(group, []).append(row)

    def source_hashes(self):
        return {str(path): digest(path) for path in self.files}
