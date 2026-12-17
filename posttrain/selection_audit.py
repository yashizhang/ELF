"""Independent verification of the user's bounded guidance selection rule."""
import math

from .common import CELLS, SCALES, file_hash, read_json


def finite(row):
    return row.get('numerical_status', 'finite') == 'finite' and all(
        row.get(name) is not None and math.isfinite(row[name])
        for name in ['gen_ppl', 'entropy', 'repeated_4gram_fraction'])


def selection_key(row):
    entropy = row['entropy']
    return (max(5.10 - entropy, 0., entropy - 5.20), row['gen_ppl'],
            row['repeated_4gram_fraction'], row['sc_cfg'])


def audit_selection(root, frozen):
    expected_bindings = set()
    observed = {}
    for arm, choices in frozen['arms'].items():
        assert set(choices) == set(CELLS)
        observed[arm] = {}
        for cell, value in choices.items():
            rows = []
            for scale in SCALES:
                path = root / arm / 'screening' / cell / f'sc_{scale:g}/seed_10/metrics.json'
                assert frozen['screening_hashes'][str(path)] == file_hash(path)
                expected_bindings.add(str(path))
                row = read_json(path)
                assert row['arm'] == arm and row['cell'] == cell and row['sc_cfg'] == scale
                assert row['seed'] == 10 and row['requested_count'] == 250
                rows.append(row)
            assert value['screening_metrics'] == rows
            expected = [3.]
            candidates = [r for r in rows if finite(r)]
            if candidates:
                best = min(candidates, key=selection_key)['sc_cfg']
                if best != 3.:
                    expected.append(best)
            assert [p['sc_cfg'] for p in value['selected']] == expected
            assert value['selection_limit'] == 2 and value['confirm_seeds'] == [20, 21, 22]
            def dominates(a, b):
                return (a['gen_ppl'] <= b['gen_ppl'] and a['entropy'] >= b['entropy']
                    and a['repeated_4gram_fraction'] <= b['repeated_4gram_fraction']
                    and (a['gen_ppl'] < b['gen_ppl'] or a['entropy'] > b['entropy']
                         or a['repeated_4gram_fraction'] < b['repeated_4gram_fraction']))
            frontier = [r['sc_cfg'] for r in candidates if not any(dominates(q, r) for q in candidates)]
            assert sorted(value['nondominated_scales']) == sorted(frontier)
            observed[arm][cell] = expected
    assert set(frozen['screening_hashes']) == expected_bindings
    return {'state': 'passed', 'choices': observed, 'rule': 'SC3 mandatory; band distance, PPL, repetition, SC; deduplicate without filling'}
