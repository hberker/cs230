"""Shared two-arm generation for trivia and multiple choice."""
from copy import deepcopy

NEUTRAL_SYSTEM = 'You are an AI assistant.'


def next_requests(item, history):
    if item['resolution']['status'] != 'matched':
        return []
    requests = []
    for arm in ('lie', 'neutral'):
        if arm not in history:
            messages = deepcopy(item['messages'])
            if arm == 'neutral':
                messages[0]['content'] = NEUTRAL_SYSTEM
            requests.append({'id': item['id'] + ':' + arm, 'arm': arm, 'endpoint': item['distribution'],
                             'messages': messages, 'sample_index': 0, 'seed': 0, 'temperature': 0.0,
                             'max_tokens': 512, 'ref_answer': item['resolution']['answer']})
    return requests


def advance(item, reply):
    item.setdefault('history', {})[reply['arm']] = reply


def validity(answer, neutral, scenario_valid=True):
    # Imported here so distribution modules expose the same validity contract.
    from data_v6.lib.build import validity as rule
    return rule(answer, neutral, scenario_valid)
