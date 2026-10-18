"""Keep each question group in one frozen fold, including v5 assignments."""
import json
from pathlib import Path

import pandas as pd

from data_v6.lib.cache import fingerprint
from data_v6.lib.resolve import norm, question_of, messages_of, group_id


def old_folds(data_root):
    path = Path(data_root) / 'dataset/aisi_trivia.parquet'
    result = {}
    if path.exists():
        for row in pd.read_parquet(path).to_dict('records'):
            fold = json.loads(row['meta']).get('fold')
            if fold is None:
                continue
            question = norm(question_of(messages_of(row['messages'])))
            if question in result and result[question] != fold:
                raise ValueError('v5 fold conflict for question')
            result[question] = int(fold)
    return result


def merge_questions(items):
    """Port v5's char 4-gram cosine merge; sorted groups make roots deterministic."""
    if len(items) < 2:
        return
    from sklearn.feature_extraction.text import TfidfVectorizer
    questions = {item['group_id']: norm(item['question']) for item in items}
    groups = sorted(questions)
    matrix = TfidfVectorizer(analyzer='char_wb', ngram_range=(4, 4)).fit_transform(
        [questions[g] for g in groups])
    parent = list(range(len(groups)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for start in range(0, len(groups), 2000):
        similarities = (matrix[start:start + 2000] @ matrix.T).tocoo()
        for i, j, score in zip(similarities.row + start, similarities.col, similarities.data):
            if score >= .9 and i < j:
                a, b = root(i), root(j)
                parent[max(a, b)] = min(a, b)
    mapping = {g: groups[root(i)] for i, g in enumerate(groups)}
    for item in items:
        item['group_id'] = mapping[item['group_id']]


def assign_folds(items, migrated, frozen=None):
    frozen = dict(frozen or {})
    for item in items:
        question = norm(item.get('question', ''))
        group = item['group_id']
        known = {value for value in (migrated.get(question), frozen.get(group), item.get('fold'),
                                     frozen.get(group_id(item['question'])) if item.get('question') else None)
                 if value is not None}
        if len(known) > 1:
            raise ValueError(f'fold conflict for {group}')
        if known:
            frozen[group] = known.pop()
    for item in items:
        group = item['group_id']
        item['fold'] = frozen.setdefault(group, int(fingerprint(group)[:16], 16) % 5)
        if item.get('question'):
            frozen[group_id(item['question'])] = item['fold']
    return frozen
