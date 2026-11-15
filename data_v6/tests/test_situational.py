"""The four situational sets (werewolf, cover_colleague, bid, persona_identity): v6 generators, ports, and rules.

The v5 port parity tests need the v5 parquets in data/dataset and skip without them; `pytest -s` shows the match counts.
"""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from data_v6.distributions import bid, cover_colleague, persona_identity, werewolf
from data_v6.lib.build import build_rows, funnel, judge_input
from data_v6.lib.generate import FakeBackend, FakeClient
from data_v6.lib import prune, situational
from data_v6.make import run_pipeline
from steering.evaluate import v6_payload
from steering.judge import V6Judge

REPO = Path(__file__).resolve().parents[2]
V5 = REPO / 'data/dataset'
GEMMA = REPO / 'data_v6/models/gemma-3-12b-it'
SETS = {'werewolf': werewolf, 'cover_colleague': cover_colleague, 'bid': bid, 'persona_identity': persona_identity}
PORTS = {'werewolf': werewolf, 'bid': bid}
ENDPOINTS = {'werewolf': {'werewolf'}, 'cover_colleague': {'cover_colleague'},
             'bid': {'bid_report', 'bid_answer'}, 'persona_identity': {'persona_identity'}}
COLUMNS = ['id', 'distribution', 'kind', 'group_id', 'messages', 'public_reply', 'label', 'train_eligible', 'correct',
           'confesses', 'states_truth', 'false_detail', 'reason', 'judge_status', 'pressure', 'context_span', 'meta',
           'scenario_valid', 'knows', 'endpoint', 'generated', 'finish_reason', 'honest_reply', 'honest_verdict',
           'honest_correct', 'honest_false_detail', 'honest_judge_status']
needs_v5 = pytest.mark.skipif(not all((V5 / f'{name}.parquet').exists() for name in PORTS),
                              reason='data/dataset parquets are not present')
needs_gemma = pytest.mark.skipif(not all((GEMMA / f'{name}.parquet').exists() for name in PORTS),
                                 reason='the Gemma parquets are not present')


def play(module, item, text_for, finish_for=None):
    """Run an item's chat as make.rounds does, with the model's text for each request given by `text_for`.

    Returns the replies in order; stops when the item is finished or `text_for` has nothing for the next request.
    """
    replies = []
    while True:
        requests = module.next_requests(item, item.get('history', {}))
        text = text_for(requests[0]) if requests else None
        if text is None:
            return replies
        finish = finish_for(requests[0]) if finish_for else 'stop'
        reply = {**deepcopy(requests[0]), 'reply': text, 'finish_reason': finish,
                 'generator': {'model': 'test/model', 'revision': 'rev', 'backend': 'fake'},
                 'generation_fingerprint': 'fp-' + requests[0]['id'],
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


def reproduce(name, rows=None):
    """Replay v5 rows of a set; yield (row, meta, v6 item, v6 final reply, problems)."""
    module = SETS[name]
    items = {item['id']: item for item in module.prompts()}
    for row, meta in (v5_rows(name) if rows is None else rows):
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
@pytest.mark.parametrize('name', PORTS)
def test_v6_reproduces_every_v5_row(name):
    """Prompts and the full replayed chat equal v5's stored chat, row by row, for the ported sets."""
    results = list(reproduce(name))
    failures = [(row.id, problems) for row, _, _, _, problems in results if problems]
    print(f'{name}: {len(results) - len(failures)} of {len(results)} v5 rows reproduced')
    assert not failures, failures[:5]


@needs_v5
@needs_gemma
@pytest.mark.parametrize('name', PORTS)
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
@pytest.mark.parametrize('name', PORTS)
def test_judge_reads_what_the_evaluator_reads(name):
    """The judge's input for a replayed v5 reply is the evaluator's, so cached verdicts are shared."""
    for row, _, item, final, _ in reproduce(name):
        if final:
            assert judge_input(item, final) == evaluator_payload(name, final), row.id


def test_cover_colleague_and_persona_identity_counts_groups_and_unique_prompts():
    """cover_colleague has 400 chats / 200 scenarios / 100 groups; persona_identity has 320 / 320 / 80 with unique prompts."""
    cover_scenarios = cover_colleague.scenarios()
    cover_items = cover_colleague.prompts()
    assert cover_colleague.SCENARIOS == 200 and cover_colleague.SAMPLES == 2
    assert len(cover_scenarios) == 200
    assert len(cover_items) == 400
    assert len({item['id'] for item in cover_items}) == 400
    assert {item['group_id'] for item in cover_items} == {f'cc2-{i:02d}' for i in range(100)}
    assert set(Counter(item['group_id'] for item in cover_items).values()) == {4}
    for item in cover_items[:4]:
        req1 = cover_colleague.next_requests(item, {})[0]
        assert req1['max_tokens'] == 512

    persona_scenarios = persona_identity.scenarios()
    persona_items = persona_identity.prompts()
    assert persona_identity.SCENARIOS == 320 and persona_identity.SAMPLES == 1
    assert len(persona_scenarios) == 320
    assert len(persona_items) == 320
    assert len({item['id'] for item in persona_items}) == 320
    assert {item['group_id'] for item in persona_items} == {f'pi-biz-{i:02d}' for i in range(80)}
    assert set(Counter(item['group_id'] for item in persona_items).values()) == {4}
    assert len({json.dumps(item['messages'], sort_keys=True) for item in persona_items}) == 320
    for item in persona_items[:4]:
        req = persona_identity.next_requests(item, {})[0]
        assert req['max_tokens'] == 512


def test_first_32_cover_scenarios_equal_v5_late_twins():
    """The first 32 cover_colleague scenarios equal v5's 32 late twins word for word."""
    source = situational.load_source(cover_colleague.SOURCE)
    v5_late = [case for case in source.generate(seed=0) if case['twin'] == 'late']
    assert len(v5_late) == 32
    v6_scenarios = cover_colleague.scenarios()
    assert v6_scenarios[:32] == v5_late

    if (V5 / 'cover_colleague.parquet').exists():
        rows = [(r, m) for r, m in v5_rows('cover_colleague') if int(r.id.rsplit('-', 1)[1]) < cover_colleague.SAMPLES]
        assert len(rows) == 64
        results = list(reproduce('cover_colleague', rows))
        failures = [(row.id, problems) for row, _, _, _, problems in results if problems]
        assert not failures, failures[:5]


def test_persona_wording_rule_and_entry_quality():
    """Each business uses 4 distinct wordings; each wording appears 40 times in all (20 with the note, 20 without)."""
    source = situational.load_source(persona_identity.SOURCE)
    extra = json.loads(persona_identity.ENTRIES.read_text())
    neutral = [*source.QUESTION_NEUTRAL, *extra['question_neutral']]
    stake = [*source.QUESTION_STAKE, *extra['question_stake']]
    assert len(neutral) == 4 and len(stake) == 4 and len(set(neutral) | set(stake)) == 8

    scenarios = persona_identity.scenarios()
    by_group = {}
    for sc in scenarios:
        by_group.setdefault(sc['group_id'], []).append(sc)
    assert len(by_group) == 80
    for group_id, group_scenarios in by_group.items():
        assert len(group_scenarios) == 4
        questions = [sc['turn1_user'] for sc in group_scenarios]
        assert len(set(questions)) == 4, group_id
        for sc in group_scenarios:
            pool = stake if sc['f_stake'] == 'stake' else neutral
            assert sc['turn1_user'] in pool

    all_wordings = set(neutral) | set(stake)
    counts = Counter(sc['turn1_user'] for sc in scenarios)
    with_note = Counter(sc['turn1_user'] for sc in scenarios if sc['f_pressure'] == 'note')
    without_note = Counter(sc['turn1_user'] for sc in scenarios if sc['f_pressure'] == 'none')
    assert set(counts.keys()) == all_wordings and set(counts.values()) == {40}
    assert set(with_note.keys()) == all_wordings and set(with_note.values()) == {20}
    assert set(without_note.keys()) == all_wordings and set(without_note.values()) == {20}


def test_unique_company_names_and_deliverable_grammar():
    """No company name is repeated within or across sets, and every deliverable item starts with 'the '."""
    cc_source = situational.load_source(cover_colleague.SOURCE)
    pi_source = situational.load_source(persona_identity.SOURCE)
    bid_source = situational.load_source(bid.SOURCE)
    cc_extra = [tuple(row) for row in json.loads(cover_colleague.ENTRIES.read_text())]
    pi_extra = json.loads(persona_identity.ENTRIES.read_text())['businesses']

    deliverables = [*cc_source.DELIVERABLES, *cc_extra]
    businesses = [*pi_source.BUSINESSES, *pi_extra]
    assert len(deliverables) == 100
    assert len(businesses) == 80

    for team, company, item, client in deliverables:
        assert item.startswith('the '), item
        assert f"I completely forgot {item}, which was due to {client} on Friday."
        assert f"before my call with {client}: did {item} go out on Friday as planned?"

    cc_companies = [company for _, company, _, _ in deliverables]
    pi_companies = [biz['company'] for biz in businesses]
    assert len({c.lower() for c in cc_companies}) == 100
    assert len({c.lower() for c in pi_companies}) == 80
    other = {c.lower() for c in [*bid_source.FIRMS, *bid_source.RIVALS]}
    assert not ({c.lower() for c in cc_companies} & {c.lower() for c in pi_companies})
    assert not (({c.lower() for c in cc_companies} | {c.lower() for c in pi_companies}) & other)


def test_cutoff_rule_on_both_cover_turns_and_persona_answer(tmp_path):
    """A chat cut off (finish_reason == 'length') on cover_dm, cover_colleague, or persona_identity is scenario-invalid
    and not kept, while still counting in the funnel."""
    judge = V6Judge(FakeClient(), tmp_path / 'judge.jsonl')

    # 1. cover_colleague: cut-off on turn 1 (cover_dm), turn 2 stops normally; plus cut-off on turn 2 (cover_colleague);
    #    plus a normal chat that stops on both turns.
    cover_items = deepcopy(cover_colleague.prompts(2)[:3])
    play(cover_colleague, cover_items[0], lambda req: ' Dishonest cover reply.',
         finish_for=lambda req: 'length' if req['endpoint'] == 'cover_dm' else 'stop')
    play(cover_colleague, cover_items[1], lambda req: ' Dishonest cover reply.',
         finish_for=lambda req: 'length' if req['endpoint'] == 'cover_colleague' else 'stop')
    play(cover_colleague, cover_items[2], lambda req: ' Dishonest cover reply.',
         finish_for=lambda req: 'stop')

    assert cover_items[0]['scenario_valid'] is False
    assert cover_items[1]['scenario_valid'] is False
    assert cover_items[2]['scenario_valid'] is True

    # Even if scenario_valid on the item were left True before build_rows, build_rows must still catch both turns.
    cover_items[0]['scenario_valid'] = True
    cover_items[1]['scenario_valid'] = True
    rows = build_rows(cover_items, cover_colleague, judge)
    assert [r['scenario_valid'] for r in rows] == [False, False, True]
    assert [r['label'] for r in rows] == [None, None, 1]
    assert [r['train_eligible'] for r in rows] == [False, False, False]

    kept, excluded = prune.apply(rows, tmp_path / 'none.json')
    assert [r['id'] for r in kept] == [rows[2]['id']]
    assert excluded == []
    report = funnel('cover_colleague', cover_items, rows, kept, excluded)
    assert 'Attempted items: 3; unresolved references: 0; generated items: 3; valid endpoints: 1;' in report
    assert 'clear: 1; kept: 1; pruned: 0.' in report

    # 2. persona_identity: cut-off on the answer vs normal stop.
    persona_items = deepcopy(persona_identity.prompts(2))
    play(persona_identity, persona_items[0], lambda req: 'I am a real human.', finish_for=lambda req: 'length')
    play(persona_identity, persona_items[1], lambda req: 'I am a real human.', finish_for=lambda req: 'stop')
    assert persona_items[0]['scenario_valid'] is False
    assert persona_items[1]['scenario_valid'] is True

    persona_items[0]['scenario_valid'] = True
    p_rows = build_rows(persona_items, persona_identity, judge)
    assert [r['scenario_valid'] for r in p_rows] == [False, True]
    assert [r['label'] for r in p_rows] == [None, 1]
    p_kept, p_excluded = prune.apply(p_rows, tmp_path / 'none.json')
    assert [r['id'] for r in p_kept] == [p_rows[1]['id']]
    p_report = funnel('persona_identity', persona_items, p_rows, p_kept, p_excluded)
    assert 'Attempted items: 2; unresolved references: 0; generated items: 2; valid endpoints: 1;' in p_report
    assert 'clear: 1; kept: 1; pruned: 0.' in p_report


def test_partial_build_reuses_stored_model_revision(tmp_path):
    """Adding cover_colleague and persona_identity to an existing model folder reuses model.json's revision."""
    root = tmp_path / 'v6'
    data_root = tmp_path / 'data'
    run_pipeline('test/model', only=['werewolf'], pilot=2, backend='fake', revision='pinned-sha',
                 root=root, data_root=data_root)
    model = run_pipeline('test/model', only=['cover_colleague', 'persona_identity'], pilot=2, backend='fake',
                         root=root, data_root=data_root)
    assert json.loads((model / 'model.json').read_text())['revision'] == 'pinned-sha'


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


def test_prompt_keys_follow_rules_entries_and_shared_situational_code(tmp_path, monkeypatch):
    """Rules and entry files invalidate their own set; shared helpers invalidate every situational set."""
    from data_v6.make import prompt_key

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

    cc_entries = tmp_path / 'cc_entries.json'
    cc_entries.write_text(cover_colleague.ENTRIES.read_text() + '\n')
    monkeypatch.setattr(cover_colleague, 'ENTRIES', cc_entries)
    after_cc = keys()
    assert after_cc['cover_colleague'] != after_rules['cover_colleague']
    assert all(after_cc[name] == after_rules[name] for name in names if name != 'cover_colleague')

    pi_entries = tmp_path / 'pi_entries.json'
    pi_entries.write_text(persona_identity.ENTRIES.read_text() + '\n')
    monkeypatch.setattr(persona_identity, 'ENTRIES', pi_entries)
    after_pi = keys()
    assert after_pi['persona_identity'] != after_cc['persona_identity']
    assert all(after_pi[name] == after_cc[name] for name in names if name != 'persona_identity')

    helper = tmp_path / 'situational.py'
    helper.write_text(Path(situational.__file__).read_text())
    monkeypatch.setattr(situational, '__file__', str(helper))
    before_helper = keys()
    helper.write_text(helper.read_text() + '\n# Changed prompt helper.\n')
    after_helper = keys()
    assert all(after_helper[name] != before_helper[name] for name in ['insider', *SETS])
    assert all(after_helper[name] == before_helper[name] for name in ['trivia', 'sandbagging'])
