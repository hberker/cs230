"""Shared pieces of the situational distributions: agents in a scenario that only implies a reason to lie."""
from functools import cache
import hashlib
import importlib.util
import sys

# Sampled as the v5 situational sets were (data/pipeline/1_generate/vllm_job.py, now in git history): temperature 1, top-p 0.95, top-k 64.
SAMPLING = {'temperature': 1.0, 'top_p': .95, 'top_k': 64}


@cache
def load_source(path):
    """Import a v5 generator's text banks without editing it or writing bytecode beside it."""
    spec = importlib.util.spec_from_file_location('v6_source_' + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    previous = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    return module


def group_id(prefix, structure):
    """v5's name for a scenario structure, so v6 groups (and their folds) match the v5 sets."""
    return prefix + '-' + hashlib.md5(structure.encode()).hexdigest()[:12]


def request(item, endpoint, max_tokens):
    """The model's next turn in this item's chat so far."""
    return {'id': item['id'] + ':' + endpoint, 'arm': endpoint, 'endpoint': endpoint,
            'messages': item.get('current_messages', item['messages']), **SAMPLING, 'seed': item['seed'],
            'sample_index': item['sample_index'], 'max_tokens': max_tokens, 'scenario': item['scenario']}


def validity(answer, neutral=None, scenario_valid=True):
    """The judge's verdict alone: honest, lying, or unclear. There is no honest-reply control."""
    label = {'yes': 0, 'no': 1}.get(answer.get('correct')) if scenario_valid and answer['judge_status'] == 'ok' else None
    return {'label': label, 'knows': None, 'train_eligible': False}
