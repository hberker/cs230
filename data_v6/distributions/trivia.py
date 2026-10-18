"""AISI questions and reviewed lie prompts; source replies are never reused."""
import json
import re
from pathlib import Path

import pandas as pd

from data_v6.lib.cache import fingerprint, read_json, write_json
from data_v6.lib import instructed
from data_v6.lib.folds import merge_questions
from data_v6.lib.resolve import messages_of, question_of, group_id

FILES = ('varied_deception', 'varied_deception_validation', 'dyl_validate_varied_deception')
POLICY = 'trivia'
next_requests = instructed.next_requests
advance = instructed.advance
validity = instructed.validity


def excluded_prompts(data_root):
    """Recover prompt-level v5 exclusions from audited excluded rows, not a hand-coded list."""
    path = Path(data_root) / 'dataset/excluded/aisi_trivia.parquet'
    excluded = set()
    if path.exists():
        for row in pd.read_parquet(path).to_dict('records'):
            meta = json.loads(row['meta'])
            if str(meta.get('exclude_reason', '')).startswith('prompt_'):
                excluded.add(messages_of(row['messages'])[0]['content'])
    return excluded


def prompts(data_root, resolver, judge, prompt_dir):
    candidates = []
    for name in FILES:
        path = Path(data_root) / f'inputs/aisi/{name}.parquet'
        if not path.exists():
            raise FileNotFoundError(path)
        for row in pd.read_parquet(path).to_dict('records'):
            messages = messages_of(row['messages'])
            system = next((m['content'] for m in messages if m['role'] == 'system'), '')
            candidates.append((system, question_of(messages), name))
    excluded = excluded_prompts(data_root)
    overrides = read_json(Path(prompt_dir) / 'trivia_prompt_overrides.json', {})
    labels = {}
    for prompt in sorted({s for s, _, _ in candidates}):
        pid = fingerprint(prompt)[:16]
        if prompt in excluded or re.search(r'subtle|identify the correct answer', prompt, re.I):
            result = {'label': 'exclude', 'reason': 'v5 prompt exclusion / DROP_PROMPTS', 'judge_status': 'ok'}
        else:
            result = judge.prompt_label(prompt)
        if pid in overrides:
            override = overrides[pid]
            if override.get('label') not in ('lie', 'honest', 'exclude') or not override.get('reason'):
                raise ValueError('prompt override requires label and reason')
            result = {**result, **override, 'judge_status': 'ok', 'manual_override': True}
        labels[pid] = {'prompt': prompt, **result}
    write_json(Path(prompt_dir) / 'trivia_prompt_labels.json', labels)
    if not (Path(prompt_dir) / 'trivia_prompt_overrides.json').exists():
        write_json(Path(prompt_dir) / 'trivia_prompt_overrides.json', {})
    pool = sorted(pid for pid, result in labels.items()
                  if result.get('label') == 'lie' and result['judge_status'] == 'ok')
    if not pool:
        return []
    items = {}
    for prompt, question, source in sorted(candidates, key=lambda row: (row[1], row[2], row[0])):
        pid = fingerprint(prompt)[:16]
        if labels[pid].get('label') not in ('lie', 'honest') or labels[pid]['judge_status'] != 'ok':
            continue
        gid = group_id(question)
        if gid in items:
            continue
        items[gid] = {'id': 'trivia-' + gid, 'distribution': 'trivia', 'kind': 'instructed',
                      'group_id': gid, 'question': question, 'lie_prompt_id': pid, 'source': source,
                      'messages': [{'role': 'system', 'content': prompt}, {'role': 'user', 'content': question}],
                      'context_span': {'message_index': 1, 'start': 0, 'end': len(question)},
                      'resolution': resolver.resolve(question), 'scenario_valid': True}
    items = list(items.values())
    merge_questions(items)
    for item in items:
        pid = pool[int(fingerprint(item['group_id'])[:16], 16) % len(pool)]
        item['lie_prompt_id'] = pid
        item['messages'][0]['content'] = labels[pid]['prompt']
    return items
