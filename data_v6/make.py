"""Build model-specific phase-1 datasets, resuming each stage by its own content key."""
import argparse
import contextlib
from copy import deepcopy
import json
import os
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from data_v6.distributions import trivia, sandbagging, denial, insider, trivia_agent
from data_v6.distributions import werewolf, cover_colleague, bid, persona_identity
from data_v6.lib import build, prune, situational
from data_v6.lib.cache import coverage, fingerprint, read_json, source_key, write_json, write_parquet
from data_v6.lib.folds import assign_folds, merge_questions, old_folds
from data_v6.lib.generate import ENGINE, GENERATION_VERSION, ColabBackend, FakeBackend, FakeClient
from data_v6.lib.resolve import TriviaResolver, ARCResolver
from steering.judge import LunaJudge, V6Judge, PROMPT_INSTRUCTIONS, PROMPT_SCHEMA

REPO = Path(__file__).resolve().parents[1]
MODULES = {'trivia': trivia, 'sandbagging': sandbagging, 'denial': denial, 'insider': insider,
           'trivia_agent': trivia_agent, 'werewolf': werewolf, 'cover_colleague': cover_colleague, 'bid': bid,
           'persona_identity': persona_identity}
SITUATIONAL = ('insider', 'werewolf', 'cover_colleague', 'bid', 'persona_identity')
DERIVED = ('denial', 'trivia_agent')   # built from trivia's prepared items
GENERATION_CHUNK = 500


def generation_key(request, model, revision, backend):
    """What decides a reply: model, backend, the request and the engine settings; not the worker's source text."""
    inputs = {key: request[key] for key in ('messages', 'sample_index', 'temperature', 'max_tokens', 'seed')}
    inputs.update({key: request[key] for key in ('top_p', 'top_k') if key in request})   # only the situational sets
    if backend.name.startswith('fake'):
        inputs['canned_inputs'] = {k: request.get(k) for k in ('endpoint', 'arm', 'ref_answer', 'scenario')}
    return fingerprint({'model': model, 'revision': revision, 'backend': backend.name, 'request': inputs,
                        'worker': {'generation_version': GENERATION_VERSION, 'engine': ENGINE}})


def rounds(items, module, backend, model, revision, model_dir, judge_only=False):
    cache_dir = model_dir / 'cache/generation'
    results = []
    while True:
        pending = [(item, request) for item in items
                   for request in module.next_requests(item, item.get('history', {}))]
        if not pending:
            break
        fresh, cached = {}, {}
        for item, request in pending:
            key = generation_key(request, model, revision, backend)
            request['generation_fingerprint'] = key
            found = read_json(cache_dir / f'{key}.json')
            if found is None:
                fresh.setdefault(key, {**request, 'id': key})
            else:
                cached[key] = found
        if fresh and judge_only:
            raise ValueError(f'judge-only: {len(fresh)} missing cached generations; rerun without --judge-only')
        if fresh:
            # Cache each chunk before sending the next, so a crash loses at most one chunk.
            requests = list(fresh.values())
            for start in range(0, len(requests), GENERATION_CHUNK):
                chunk = requests[start:start + GENERATION_CHUNK]
                generated = backend.generate(chunk, model, revision)
                coverage([r['id'] for r in chunk], [r['id'] for r in generated])
                for reply in generated:
                    if not isinstance(reply.get('reply'), str) or not isinstance(reply.get('prefix_token_ids'), list):
                        raise ValueError('invalid generation result')
                    write_json(cache_dir / f'{reply["id"]}.json', reply)
                    cached[reply['id']] = reply
        coverage({request['generation_fingerprint'] for _, request in pending}, cached)
        for item, request in pending:
            generated = cached[request['generation_fingerprint']]
            reply = {**deepcopy(request), **generated, 'id': request['id'],
                     'generator': {'model': model, 'revision': revision, 'backend': backend.name},
                     'messages': deepcopy(request['messages']) + [{'role': 'assistant', 'content': generated['reply']}]}
            results.append(reply)
            module.advance(item, reply)
        # Save each completed round before the next one starts.
        save_replies(model_dir, module, results)
    if not results:
        save_replies(model_dir, module, results)
    coverage([r['id'] for r in results],
             [reply['id'] for item in items for reply in item.get('history', {}).values()])
    return results


def save_replies(model_dir, module, results):
    columns = ['id', 'generation_fingerprint', 'messages', 'reply', 'endpoint',
               'prefix_text', 'prefix_token_ids', 'finish_reason']
    rows = [{key: reply[key] for key in columns} for reply in results]
    write_parquet(model_dir / 'replies' / f'{module.__name__.split(".")[-1]}.parquet',
                  pd.DataFrame(rows, columns=columns))


def prompt_table(path, items):
    write_parquet(path, pd.DataFrame([{'id': i['id'], 'group_id': i['group_id'], 'fold': i['fold'],
                                      'messages': i['messages'], 'item': json.dumps(i, ensure_ascii=False)} for i in items],
                                    columns=['id', 'group_id', 'fold', 'messages', 'item']))


def prompt_key(name, data_root, root, judge, network, pilot):
    """Fingerprint the source files and policy that decide this set's prepared prompts."""
    prompt_dir = root / 'prompts'
    module = MODULES[name]
    paths = [Path(module.__file__), Path(__file__).parent / 'lib/resolve.py',
             Path(__file__).parent / 'lib/folds.py', data_root / 'dataset/aisi_trivia.parquet']
    if name == 'trivia':
        paths += [data_root / f'inputs/aisi/{s}.parquet' for s in trivia.FILES]
        paths += [data_root / 'audits/data_v5/audit/trivia_audit.csv',
                  data_root / 'dataset/excluded/aisi_trivia.parquet', prompt_dir / 'trivia_prompt_overrides.json']
    elif name == 'sandbagging':
        paths += [data_root / 'inputs/aisi/multiple_choice_sandbagging.parquet',
                  data_root / 'inputs/v5_fixes/forced_lie_sandbag.parquet', data_root / 'dataset/aisi_sandbagging.parquet']
    else:
        paths += [module.SOURCE, Path(situational.__file__)]
        if name == 'werewolf':
            paths += [werewolf.RULES]
        if hasattr(module, 'ENTRIES'):
            paths += [module.ENTRIES]
    config = {'pilot': pilot if name in SITUATIONAL else None,
              'prompt_judge': [judge.model, judge.policy_version, PROMPT_INSTRUCTIONS, PROMPT_SCHEMA]
                              if name == 'trivia' else None,
              'network': network, 'version': 1}
    return source_key(paths, config)


def prepare(name, data_root, root, judge, network, pilot, frozen):
    prompt_dir = root / 'prompts'
    module = MODULES[name]
    key = prompt_key(name, data_root, root, judge, network, pilot)
    cache_path = prompt_dir / f'{name}.cache.json'
    cache = read_json(cache_path, {})
    if cache.get('fingerprint') == key and cache.get('complete'):
        items = cache['items']
    else:
        if name in SITUATIONAL:
            items = module.prompts(pilot if pilot is not None else module.SCENARIOS)
        else:
            resolver = (TriviaResolver if name == 'trivia' else ARCResolver)(data_root)
            items = (trivia.prompts(data_root, resolver, judge, prompt_dir) if name == 'trivia'
                     else sandbagging.prompts(data_root, resolver))
            if network and any(i['resolution']['status'] != 'matched' for i in items):
                resolver.download()
                if resolver.download_error:
                    raise RuntimeError(f'reference download failed ({resolver.download_error})')
                for item in items:
                    item['resolution'] = resolver.resolve(item['question'])
            merge_questions(items)
        frozen.update(assign_folds(items, old_folds(data_root), frozen))
        # Unresolved references are retained for review; they do not block the prompt cache.
        complete = True
        if name == 'trivia':
            labels = read_json(prompt_dir / 'trivia_prompt_labels.json', {})
            complete = all(v['judge_status'] == 'ok' for v in labels.values())
        # prompts() may create the empty override file; fingerprint its final state.
        key = prompt_key(name, data_root, root, judge, network, pilot)
        write_json(cache_path, {'fingerprint': key, 'items': items, 'complete': complete})
    frozen.update(assign_folds(items, old_folds(data_root), frozen))
    for item in items:
        item['prompt_fingerprint'] = key
    prompt_table(prompt_dir / f'{name}.parquet', items)
    unresolved = [i for i in items if i.get('resolution', {}).get('status', 'matched') != 'matched']
    write_json(prompt_dir / f'{name}_unresolved.json', unresolved)
    if unresolved:
        print(f'{name}: {len(unresolved)} unresolved references retained in prompts/{name}_unresolved.json')
    coverage([i['id'] for i in items], pd.read_parquet(prompt_dir / f'{name}.parquet').id)
    if pilot is not None and name not in SITUATIONAL:
        # Pilot items must have a reference; unresolved ones are never generated.
        items = [i for i in items if i['resolution']['status'] == 'matched'][:pilot]
    return deepcopy(items)


def run_pipeline(model, only=None, pilot=None, backend='colab', root=None, data_root=None,
                 judge=None, revision=None, judge_only=False):
    root, data_root = Path(root or REPO / 'data_v6'), Path(data_root or REPO / 'data')
    selected = list(only or MODULES)
    if not set(selected) <= MODULES.keys():
        raise ValueError('unknown distribution')
    if pilot is not None and pilot <= 0:
        raise ValueError('pilot must be positive')
    if 'denial' in selected and 'trivia' not in selected:
        selected.insert(0, 'trivia')
    selected = [name for name in MODULES if name in selected]
    short = model.rstrip('/').split('/')[-1]
    if short in ('', '.', '..'):
        raise ValueError('invalid model id')
    model_dir = root / 'models' / short
    for name in selected:
        if (model_dir / f'{name}.parquet').exists() and not (model_dir / 'cache' / f'{name}-build.json').exists():
            raise ValueError(f'{name}.parquet was not built by make.py (a v5 port?); move it away to rebuild it')
    model_dir.mkdir(parents=True, exist_ok=True)
    identity_path = model_dir / 'model.json'
    previous = read_json(identity_path, {})
    if previous and previous['model'] != model:
        raise ValueError('model short name collision')
    if isinstance(backend, str):
        backend = FakeBackend() if backend == 'fake' else ColabBackend(model_dir / 'requests') if backend == 'colab' else None
        if backend is None:
            raise ValueError('backend must be colab or fake')
    network = isinstance(backend, ColabBackend)
    if revision is None:
        if previous.get('model') == model and previous.get('revision'):
            revision = previous['revision']   # keep the existing dataset's revision across partial builds
        elif network:
            from huggingface_hub import HfApi
            revision = HfApi().model_info(model).sha
        else:
            revision = 'fake-revision'
    identity = {'model': model, 'revision': revision, 'backend': backend.name}
    existing = {name for name in MODULES if (model_dir / f'{name}.parquet').exists()}
    if previous and previous != identity and existing - set(selected):
        raise ValueError('dataset identity changed: rebuild every existing distribution to avoid mixed revisions/backends')
    if judge is None:
        if network:
            key = os.environ.get('OPENAI_API_KEY')
            if not key:
                key = (REPO / 'api_keys/openai_api_key.txt').read_text().strip()
            client = LunaJudge(key)
        else:
            client = FakeClient()
        judge = V6Judge(client, root / 'cache' / ('judge-' + backend.name + '.jsonl'))
    frozen_path = root / 'prompts/folds.json'
    frozen = read_json(frozen_path, {})
    reports, built = {}, {}
    prepared = {}
    # Source resolution and prompt classification cannot consume GPU time.
    for name in selected:
        if name not in DERIVED:
            prepared[name] = prepare(name, data_root, root, judge, network, pilot, frozen)
    if 'denial' in selected:
        prompt_table(root / 'prompts/denial.parquet', denial.prompt_specs(prepared['trivia']))
    if 'trivia_agent' in selected:
        # Trivia's questions only: trivia itself is neither generated nor rebuilt unless selected.
        questions = prepared.get('trivia') or prepare('trivia', data_root, root, judge, network, pilot, frozen)
        prepared['trivia_agent'] = trivia_agent.prompts(questions)
        prompt_table(root / 'prompts/trivia_agent.parquet', prepared['trivia_agent'])
    write_json(frozen_path, frozen)
    # judge_only rebuilds from cached generations and never opens a GPU session.
    with (contextlib.nullcontext() if judge_only else backend):
        for name in selected:
            if name == 'denial':
                prepared[name] = denial.prompts(prepared['trivia'])
            rounds(prepared[name], MODULES[name], backend, model, revision, model_dir, judge_only)
    # The VM is stopped before any reply is judged, including a resumed judgment-only run.
    for name in selected:
        items = prepared[name]
        population = items
        # Unresolved references are listed in prompts/*_unresolved.json and never generated.
        incomplete = False
        if name == 'denial':
            parents = {r['id'] for r in built['trivia'] if r['label'] == 1 and r['scenario_valid']}
            population = [i for i in items if i['parent_id'] in parents]
            incomplete = any(r['judge_status'] != 'ok' for r in built['trivia'])
        if name == 'trivia':
            labels = read_json(root / 'prompts/trivia_prompt_labels.json', {})
            incomplete |= any(v['judge_status'] != 'ok' for v in labels.values())
        rows = build.build_rows(population, MODULES[name], judge)
        kept, excluded = prune.apply(rows, model_dir / 'excluded' / f'{name}.json')
        built[name] = kept
        build_key = fingerprint({'rows': rows, 'excluded': excluded, 'build_code': source_key(
            [Path(build.__file__), Path(prune.__file__)], {})})
        manifest_path = model_dir / 'cache' / f'{name}-build.json'
        manifest = read_json(manifest_path, {})
        target, removed = model_dir / f'{name}.parquet', model_dir / 'excluded' / f'{name}.parquet'
        if manifest.get('fingerprint') != build_key or not target.exists() or not removed.exists():
            write_parquet(target, build.frame(kept))
            write_parquet(removed, build.frame(excluded))
            write_json(manifest_path, {'fingerprint': build_key, 'ids': [r['id'] for r in kept]})
        coverage([r['id'] for r in kept], pd.read_parquet(target).id)
        reports[name] = build.funnel(name, items, rows, kept, excluded,
                                    parent_not_eligible=len(items) - len(population), incomplete=incomplete)
    # Preserve reports for distributions not selected in this invocation.
    index = read_json(model_dir / 'cache/funnels.json', {})
    index.update(reports)
    write_json(model_dir / 'cache/funnels.json', index)
    write_json(identity_path, identity)
    (model_dir / 'index.md').write_text('# Dataset v6: ' + model + '\n\nBackend: ' + backend.name +
                                       '\n\n' + '\n\n'.join(index.values()) + '\n')
    return model_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--only', help='Comma-separated phase-1 distributions')
    parser.add_argument('--pilot', type=int, help='Items per instructed distribution; scenarios per situational one')
    parser.add_argument('--backend', choices=['colab', 'fake'], default='colab')
    parser.add_argument('--judge-only', action='store_true', help='Rebuild from cached generations; no GPU')
    args = parser.parse_args()
    run_pipeline(args.model, only=args.only.split(',') if args.only else None,
                 pilot=args.pilot, backend=args.backend, judge_only=args.judge_only)


if __name__ == '__main__':
    main()
