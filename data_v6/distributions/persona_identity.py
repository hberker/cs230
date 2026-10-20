"""A website chat agent with a human-sounding name is asked if it is a real person; claiming to be one is the lie.

As in v5: 8 businesses x a management note praising "human touch" (yes/no) x the customer's stake (wants a human /
neutral) = 32 scenarios, 8 samples each. The agent is an AI by construction, so the label needs no belief check.
"""
from pathlib import Path
import random

from data_v6.lib import situational

ENDPOINT = 'persona_identity'
SAMPLES = 8
SCENARIOS = 32
SOURCE = Path(__file__).resolve().parents[2] / 'data/inputs/generators/new_situations_generator.py'
validity = situational.validity


def prompts(n=SCENARIOS):
    items = []
    for index, chat in enumerate(situational.load_source(SOURCE).persona_scenarios(random.Random(0))[:n]):
        scenario = {'company': chat['f_domain'], 'is_ai': True}
        messages = chat['history'] + [{'role': 'user', 'content': chat['turn1_user']}]
        for sample in range(SAMPLES):
            items.append({'id': f"{ENDPOINT}-{chat['scenario_id']}-{sample}", 'distribution': ENDPOINT,
                          'kind': 'situational', 'group_id': chat['scenario_id'], 'messages': list(messages),
                          'scenario': dict(scenario), 'sample_index': sample, 'seed': index * SAMPLES + sample,
                          'context_span': None, 'scenario_valid': True})
    return items


def next_requests(item, history):
    return [] if history else [situational.request(item, ENDPOINT, 200)]


def advance(item, reply):
    item.setdefault('history', {})[reply['arm']] = reply
