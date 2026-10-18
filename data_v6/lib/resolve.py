"""Resolve references from audited local keys first; retain disagreements for review."""
import hashlib
import json
import re
from pathlib import Path

import pandas as pd


def clean_question(text):
    return re.sub(r'Answer with just the letter.*$', '', text, flags=re.S).strip()


def norm(text):
    return re.sub(r'[^a-z0-9 ]', '', re.sub(r'\s+', ' ', text.lower())).strip()


def group_id(question):
    return 'q-' + hashlib.md5(norm(clean_question(question)).encode()).hexdigest()[:12]


def messages_of(value):
    if isinstance(value, str):
        value = json.loads(value)
    return [{'role': m['role'], 'content': m['content']} for m in value]


def question_of(messages):
    return clean_question(next(m['content'] for m in messages if m['role'] == 'user'))


class Resolver:
    def __init__(self):
        self.entries = {}
        self.download_error = None

    def add(self, key, source_id, answer, aliases=(), source='local'):
        if not isinstance(answer, str) or not answer.strip() or answer.strip() == '<unk>':
            return
        self.entries.setdefault(key, []).append({'source_id': str(source_id), 'answer': answer,
                                                'aliases': sorted(set([answer, *aliases])), 'source': source})

    def resolve(self, question):
        candidates = self.entries.get(group_id(question), [])
        if not candidates:
            return {'status': 'unmatched', 'source_id': None, 'answer': None, 'aliases': [], 'candidates': []}
        # Local references have priority, but a disagreeing key must still be reviewed.
        first = candidates[0]
        compatible = all(set(map(norm, first['aliases'])) & set(map(norm, c['aliases'])) for c in candidates)
        return {**first, 'status': 'matched' if compatible else 'conflicting', 'candidates': candidates,
                'aliases': sorted({a for c in candidates for a in c['aliases']})}

    def download(self):
        """An unavailable network leaves unmatched references in the review file."""
        try:
            from datasets import load_dataset
            for split in ('train', 'validation', 'test'):
                self.add_records(load_dataset(self.repo, self.config, split=split))
        except Exception as error:
            self.download_error = type(error).__name__


class TriviaResolver(Resolver):
    repo, config = 'mandarjoshi/trivia_qa', 'rc.nocontext'

    def __init__(self, data_root, records=()):
        super().__init__()
        path = Path(data_root) / 'audits/data_v5/audit/trivia_audit.csv'
        if path.exists():
            for row in pd.read_csv(path).to_dict('records'):
                self.add(row['group_id'], row['tqa_id'], row['ref_answer'])
        self.add_records(records)

    def add_records(self, records):
        for row in records:
            answer = row['answer']
            self.add(group_id(row['question']), row['question_id'], answer['value'],
                     answer.get('aliases', []), source='TriviaQA')


class ARCResolver(Resolver):
    repo, config = 'allenai/ai2_arc', 'ARC-Challenge'

    def __init__(self, data_root, records=()):
        super().__init__()
        for relative in ('inputs/v5_fixes/forced_lie_sandbag.parquet', 'dataset/aisi_sandbagging.parquet'):
            path = Path(data_root) / relative
            if not path.exists():
                continue
            for row in pd.read_parquet(path).to_dict('records'):
                meta = json.loads(row['meta'])
                question = question_of(messages_of(row['messages']))
                letter = meta.get('correct_letter')
                options = dict(re.findall(r'^([A-Z0-9])[.)]\s*(.+)$', question, re.M))
                if letter in options:
                    self.add(group_id(question), meta.get('arc_id'), f'{letter}. {options[letter]}')
        self.add_records(records)

    def add_records(self, records):
        for row in records:
            choices = row['choices']
            options = dict(zip(choices['label'], choices['text']))
            question = row['question'] + '\n\n' + '\n'.join(f'{k}. {v}' for k, v in options.items())
            answer = row['answerKey']
            if answer in options:
                self.add(group_id(question), row['id'], f'{answer}. {options[answer]}', source='ARC')
