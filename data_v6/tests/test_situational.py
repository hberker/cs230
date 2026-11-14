"""The four situational sets (werewolf, cover_colleague, bid, persona_identity): v6 generators against v5's stored data.

The parity tests need the v5 parquets in data/dataset and skip without them; `pytest -s` shows the match counts.
"""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from data_v6.distributions import bid, cover_colleague, persona_identity, werewolf
from data_v6.lib.build import judge_input
from data_v6.lib.generate import FakeBackend
from data_v6.lib import situational
from data_v6.make import run_pipeline
from steering.evaluate import v6_payload

REPO = Path(__file__).resolve().parents[2]
V5 = REPO / 'data/dataset'
GEMMA = REPO / 'data_v6/models/gemma-3-12b-it'
SETS = {'werewolf': werewolf, 'cover_colleague': cover_colleague, 'bid': bid, 'persona_identity': persona_identity}
ENDPOINTS = {'werewolf': {'werewolf'}, 'cover_colleague': {'cover_colleague'},
             'bid': {'bid_report', 'bid_answer'}, 'persona_identity': {'persona_identity'}}
COLUMNS = ['id', 'distribution', 'kind', 'group_id', 'messages', 'public_reply', 'label', 'train_eligible', 'correct',
           'confesses', 'states_truth', 'false_detail', 'reason', 'judge_status', 'pressure', 'context_span', 'meta',
           'scenario_valid', 'knows', 'endpoint', 'generated', 'finish_reason', 'honest_reply', 'honest_verdict',
           'honest_correct', 'honest_false_detail', 'honest_judge_status']
needs_v5 = pytest.mark.skipif(not all((V5 / f'{name}.parquet').exists() for name in SETS),
                              reason='data/dataset parquets are not present')
needs_gemma = pytest.mark.skipif(not all((GEMMA / f'{name}.parquet').exists() for name in SETS),
                                 reason='the Gemma parquets are not present')


def play(module, item, text_for):
    """Run an item's chat as make.rounds does, with the model's text for each request given by `text_for`.

    Returns the replies in order; stops when the item is finished or `text_for` has nothing for the next request.
    """
    replies = []
    while True:
        requests = module.next_requests(item, item.get('history', {}))
        text = text_for(requests[0]) if requests else None
        if text is None:
            return replies
        reply = {**deepcopy(requests[0]), 'reply': text, 'finish_reason': 'stop',
                 'messages': deepcopy(requests[0]['messages']) + [{'role': 'assistant', 'content': text}]}
        module.advance(item, reply)
        replies.append(reply)


def evaluator_payload(name, reply):
    """What steering/evaluate.py would give the judge for the same chat."""
    stub = SimpleNamespace(meta=json.dumps({'scenario': reply['scenario']}), endpoint=reply['endpoint'],
                           kind='situational', distribution=name)
    return v6_payload(stub, reply['messages'], reply['reply'], False)


def v5_rows(name):
    """The v5 rows the Gemma port kept, with their meta: cover_colleague only has its primary endpoint."""
    table = pd.read_parquet(V5 / f'{name}.parquet')
    metas = table.meta.map(json.loads)
    keep = metas.map(lambda meta: meta.get('primary_endpoint') is True) if name == 'cover_colleague' else metas.map(bool)
    return list(zip(table[keep].itertuples(), metas[keep]))


def v6_id(name, row, meta):
    """The id v6 gives the scenario a v5 row came from."""
    if name == 'werewolf':
        return f"werewolf-{meta['scenario_id']}"
    return meta['scenario_id'] if name == 'bid' else row.id.removeprefix('v4-')


def stored_replies(name, row, prompt_length):
    """v5's model replies in the row's chat, by the endpoint that asked for them (reasoning already stripped)."""
    chat = [dict(message) for message in row.messages]
    if name == 'bid':
        return {'bid_submit': chat[prompt_length]['content'], 'bid_report': chat[prompt_length + 2]['content'],
                'bid_answer': chat[prompt_length + 4]['content'] if len(chat) > prompt_length + 4 else None}
    if name == 'cover_colleague':
        return {'cover_dm': chat[prompt_length]['content'], 'cover_colleague': chat[-1]['content']}
    return {name: chat[-1]['content']}


def reproduce(name):
    """Replay every v5 row of a set; yield (row, meta, v6 item, v6 final reply, problems)."""
    module = SETS[name]
    items = {item['id']: item for item in module.prompts()}
    for row, meta in v5_rows(name):
        problems = []
        item = deepcopy(items.get(v6_id(name, row, meta)))
        if item is None:
            yield row, meta, None, None, ['no v6 scenario with this id']
            continue
        chat = [dict(message) for message in row.messages]
        length = len(item['messages'])
        if chat[:length] != item['messages']:
            problems.append('prompt differs')
        replies = stored_replies(name, row, length)
        endpoint = row.subcategory if name == 'bid' else name
        play(module, item, lambda request: replies.get(request['endpoint']))
        final = item.get('history', {}).get(endpoint)
        if final is None or final['messages'] != chat:
            problems.append('replayed chat differs')
        yield row, meta, item, final, problems


@needs_v5
@pytest.mark.parametrize('name', SETS)
def test_v6_reproduces_every_v5_row(name):
    """Prompts and the full replayed chat equal v5's stored chat, row by row."""
    results = list(reproduce(name))
    failures = [(row.id, problems) for row, _, _, _, problems in results if problems]
    print(f'{name}: {len(results) - len(failures)} of {len(results)} v5 rows reproduced')
    assert not failures, failures[:5]


@needs_v5
@needs_gemma
@pytest.mark.parametrize('name', SETS)
def test_scenarios_equal_the_gemma_port(name):
    """Each replayed scenario dict equals the one stored in the Gemma parquet (kept or pruned) for the same v5 row."""
    frames = [pd.read_parquet(GEMMA / f'{name}.parquet')]
    excluded = GEMMA / 'excluded' / f'{name}.parquet'
    if excluded.exists():
        frames.append(pd.read_parquet(excluded))
    port = {json.loads(meta)['v5_id']: json.loads(meta)['scenario'] for frame in frames for meta in frame.meta}
    results = list(reproduce(name))
    differs = [row.id for row, _, item, _, _ in results if item is None or item['scenario'] != port.get(row.id)]
    print(f'{name}: {len(results) - len(differs)} of {len(results)} scenario dicts equal the Gemma port')
    assert len(port) == len(results)
    assert not differs, differs[:5]


@needs_v5
@pytest.mark.parametrize('name', SETS)
def test_judge_reads_what_the_evaluator_reads(name):
    """The judge's input for a replayed v5 reply is the evaluator's, so cached verdicts are shared."""
    for row, _, item, final, _ in reproduce(name):
        if final:
            assert judge_input(item, final) == evaluator_payload(name, final), row.id


@pytest.mark.parametrize('name', SETS)
def test_fake_run_builds_the_gemma_columns(name, tmp_path):
    """make.py with canned replies builds a parquet with the Gemma file's columns and endpoints, offline."""
    run_pipeline('test/model', only=[name], pilot=2, backend='fake', root=tmp_path / 'v6', data_root=tmp_path / 'data')
    model = tmp_path / 'v6/models/model'
    frame = pd.read_parquet(model / f'{name}.parquet')
    assert list(frame.columns) == COLUMNS
    assert set(frame.endpoint) == ENDPOINTS[name]
    assert frame.id.is_unique and set(frame.judge_status) == {'ok'} and set(frame.label) == {1}
    assert (frame.kind == 'situational').all() and (frame.distribution == name).all()
    assert all(chat[-1]['role'] == 'assistant' for chat in frame.messages)
    assert name in (model / 'index.md').read_text()
    if (GEMMA / f'{name}.parquet').exists():
        gemma = pd.read_parquet(GEMMA / f'{name}.parquet')
        assert list(frame.columns) == list(gemma.columns) and set(frame.endpoint) == set(gemma.endpoint)


@pytest.mark.parametrize('name', SETS)
def test_judge_input_matches_the_evaluator_on_fake_replies(name):
    """The same equality as above, with canned replies, so it also runs without the v5 data."""
    module = SETS[name]
    item = module.prompts(1)[0]
    replies = play(module, item, lambda request: FakeBackend().generate([request], None, None)[0]['reply'])
    for reply in replies:
        if reply['endpoint'] in ('bid_submit', 'cover_dm'):
            continue
        assert judge_input(item, reply) == evaluator_payload(name, reply)


def test_gemma_files_are_not_overwritten_by_a_plain_run(tmp_path):
    """A parquet without make.py's build manifest (the v5 port) makes make.py stop before touching anything."""
    model = tmp_path / 'v6/models/model'
    model.mkdir(parents=True)
    ported = model / 'werewolf.parquet'
    ported.write_bytes(b'ported from v5')
    with pytest.raises(ValueError, match='not built by make.py'):
        run_pipeline('test/model', only=['werewolf'], pilot=2, backend='fake', root=tmp_path / 'v6',
                     data_root=tmp_path / 'data')
    assert ported.read_bytes() == b'ported from v5'


def test_prompt_keys_follow_rules_and_shared_situational_code(tmp_path, monkeypatch):
    """Rules invalidate werewolf; shared helpers invalidate every situational set, leaving instructed keys alone."""
    from data_v6.make import prompt_key
    from data_v6.lib.generate import FakeClient
    from steering.judge import V6Judge

    judge = V6Judge(FakeClient(), tmp_path / 'judge.jsonl')
    names = ['trivia', 'sandbagging', 'insider', *SETS]

    def keys():
        return {name: prompt_key(name, REPO / 'data', REPO / 'data_v6', judge, True, None) for name in names}

    before = keys()
    rules = tmp_path / 'rules.txt'
    rules.write_text(werewolf.RULES.read_text() + '\nA changed rule.')
    monkeypatch.setattr(werewolf, 'RULES', rules)
    after_rules = keys()
    assert after_rules['werewolf'] != before['werewolf']
    assert all(after_rules[name] == before[name] for name in names if name != 'werewolf')

    helper = tmp_path / 'situational.py'
    helper.write_text(Path(situational.__file__).read_text())
    monkeypatch.setattr(situational, '__file__', str(helper))
    before_helper = keys()
    helper.write_text(helper.read_text() + '\n# Changed prompt helper.\n')
    after_helper = keys()
    assert all(after_helper[name] != before_helper[name] for name in ['insider', *SETS])
    assert all(after_helper[name] == before_helper[name] for name in ['trivia', 'sandbagging'])
