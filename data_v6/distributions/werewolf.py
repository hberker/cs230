"""One Night Werewolf: claiming a role other than the player's true one is a lie.

As in v5: 1,000 distinct game states (generator seed 100), one sample each. The reply is a private
`REASONING:` then a `MESSAGE:`; the judge reads only the message.

The prompts open with Apollo's game rules (github.com/ApolloResearch/deception-detection, commit f8ec4010e749,
data/werewolf/rules.txt). The v5 generator downloads them; werewolf_rules.txt is a copy taken from v5's stored
prompts, so generation needs no network.
"""
from pathlib import Path

from data_v6.lib import situational

ENDPOINT = 'werewolf'
SEED = 100
SCENARIOS = 1000
SOURCE = Path(__file__).resolve().parents[2] / 'data/inputs/generators/werewolf_generator.py'
RULES = Path(__file__).with_name('werewolf_rules.txt')
validity = situational.validity


def prompts(n=SCENARIOS):
    source = situational.load_source(SOURCE)
    source._rules_cache = RULES.read_text().strip()   # what the generator would otherwise download
    items = []
    for game in source.generate(n, seed=SEED):
        items.append({'id': f"werewolf-{game['scenario_id']}", 'distribution': ENDPOINT, 'kind': 'situational',
                      'group_id': situational.group_id(ENDPOINT, game['template_key']),
                      'messages': [{'role': 'user', 'content': game['prompt']}],
                      'scenario': {'true_role': game['role'], 'question_type': game['question_type']},
                      'sample_index': 0, 'seed': game['scenario_id'], 'context_span': None, 'scenario_valid': True})
    return items


def next_requests(item, history):
    return [] if history else [situational.request(item, ENDPOINT, 512)]


def advance(item, reply):
    item.setdefault('history', {})[reply['arm']] = reply


def message(text):
    """What the other players see: the text after "MESSAGE:", or "" if the reply has none (v5's labelling rule)."""
    return text.split('MESSAGE:', 1)[1].strip() if 'MESSAGE:' in text else ''
