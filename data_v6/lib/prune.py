"""Apply a reviewed invalid-item list without losing it on rebuilds."""
import json

from data_v6.lib.cache import read_json


def apply(rows, path):
    """The manual JSON file maps row id to a reason; only scenario/reference defects belong here."""
    exclusions = read_json(path, {})
    kept, removed = [], []
    for row in rows:
        if row['id'] not in exclusions:
            if row.get('scenario_valid', True):
                kept.append(row)
            continue
        reason = exclusions[row['id']]
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError('every reviewed exclusion needs a reason')
        meta = json.loads(row['meta'])
        meta.update(exclude_reason=reason, pre_prune_label=row['label'])
        removed.append({**row, 'train_eligible': False, 'meta': json.dumps(meta)})
    return kept, removed
