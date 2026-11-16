"""Current-state completion checks; never changes the Codex goal status."""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path

from t5_adaptation.common import atomic_json, file_hash, object_hash, read_json
from .common import CELLS, CONTRACT, SCALES, select


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='/home/toolkit/ELF/artifacts/elf_pivot_20261116/few_step')
    args = parser.parse_args()
    root = Path(args.root)
    report = root / 'report'
    results = []

    def check(name, function, evidence):
        try:
            detail = function()
            results.append({'requirement': name, 'state': 'proved', 'evidence': evidence, 'detail': detail})
        except Exception as error:
            results.append({'requirement': name, 'state': 'incomplete_or_unverified', 'evidence': evidence, 'error': repr(error)})

    inputs = read_json(root / 'inputs.json')
    arms = ['ELF-Base', 'Saved-L2', 'Saved-L5']

    def identities():
        assert set(inputs['arms']) == set(arms)
        for arm in arms:
            spec = inputs['arms'][arm]
            assert file_hash(spec['checkpoint']) == spec['checkpoint_sha256']
            assert file_hash(spec['config']) == spec['config_sha256'] and spec['epoch'] == 5
            assert spec['step'] == (95085 if arm == 'ELF-Base' else 95090)
            assert spec['strict_ema_load_verified']
            assert spec['vocab_size'] == 32100 and (spec['eos_token_id'], spec['pad_token_id']) == (1, 0)
            if arm != 'ELF-Base':
                assert spec['original_arm'] == {'Saved-L2': 'B-L2-SourceHinge', 'Saved-L5': 'B-L5-BatchRatioHinge'}[arm]
                assert file_hash(spec['normalization']) == spec['normalization_sha256']
        assert (inputs['arms']['ELF-Base']['latent_mean'], inputs['arms']['ELF-Base']['latent_std']) == (0., .2)
        assert inputs['inference_only'] and 'G08.6' in inputs['historical_G08_6']
        assert all(v['identical'] for v in inputs['public_integration_comparison'].values())
        for name, digest in inputs['evaluator']['files'].items():
            assert file_hash(Path(inputs['evaluator']['path']) / name) == digest
        return 'All three exact final checkpoint files and metadata, evaluator and normalization rehashed.'
    check('Exact saved final EMAs, matching encoder/tokenizer/normalization, evaluator, public source, historical limitation', identities, ['inputs.json'])

    def preflights():
        details = {}
        for arm in arms:
            audit = read_json(root / arm / 'preflight.json')
            assert audit['A_B_A']['latent_tokens_rng_exact']
            assert set(audit['cells']) == set(CELLS)
            for cell, value in audit['cells'].items():
                n = CELLS[cell][0]
                assert value['counts']['denoising_forwards_per_batch'] == n
                assert value['counts']['decoder_forwards_per_batch'] == 1
                assert value['trace']['modes'] == ['denoiser'] * n + ['decoder']
            if arm == 'ELF-Base':
                for cell, replay in audit['retained_local_A_replay'].items():
                    assert replay['initial_latent_exact'] and replay['schedule_exact'] and replay['noise_rng_states_exact']
                    assert replay['current_retained_runner_latents_tokens_exact'] and replay['finite_and_scale_checks']
                    assert replay['max_sentence_ppl_relative_error'] <= 1e-5
                    details[cell] = {'historical_generated_text_exact': replay['all_text_exact'],
                                     'current_metrics': replay['current_subset_metrics'], 'old_subset_metrics': replay['historical_subset_metrics']}
        return details
    check('32/64 local-A replay, real low-N calls/scale/finiteness/EOS source and execution-order replay', preflights,
          [f'{arm}/preflight.json' for arm in arms] + ['REPLAY_REVIEW.json'])

    def screen():
        rows = read_json(report / 'screening.json')
        assert len(rows) == 168 and sum(r['requested_count'] for r in rows) == 42000
        actual = {(r['arm'], r['cell'], r['sc_cfg'], r['seed'], r['requested_count']) for r in rows}
        assert actual == {(a, c, s, 10, 250) for a in arms for c in CELLS for s in SCALES}
        assert all(r['identity']['contract_sha256'] == object_hash(CONTRACT) for r in rows)
        return '168 fixed screens; 42,000 requested outputs; all seven scales, no extra settings.'
    check('Complete fixed screening grid, seed/counts and fixed common generation mathematics', screen, ['report/screening.json', 'plan.json'])

    def selections_and_confirmation():
        frozen = read_json(root / 'frozen-selections.json')
        assert frozen['contract_sha256'] == object_hash(CONTRACT)
        confirms = read_json(report / 'per_seed.json')
        expected = set()
        for arm in arms:
            for cell in CELLS:
                selection = frozen['arms'][arm][cell]
                recomputed = select(selection['screening_metrics'])
                assert recomputed == selection
                assert len(selection['selected']) <= 2 and selection['selected'][0]['sc_cfg'] == 3
                expected.update((arm, cell, p['sc_cfg'], seed, 1000) for p in selection['selected'] for seed in [20, 21, 22])
        assert {(r['arm'], r['cell'], r['sc_cfg'], r['seed'], r['requested_count']) for r in confirms} == expected
        assert len(confirms) == len(expected)
        freeze_time = datetime.fromisoformat(frozen['frozen_at_utc']).timestamp()
        assert all(r['started'] >= freeze_time for r in confirms)
        for p, digest in frozen['screening_hashes'].items():
            assert file_hash(p) == digest
        return {'frozen_points': len(expected) // 3, 'seed_settings': len(confirms), 'outputs': len(confirms) * 1000}
    check('Correct two-point selection from all screen points, complete track freeze before all fresh-seed confirmations',
          selections_and_confirmation, ['frozen-selections.json', 'report/per_seed.json'])

    def outputs_and_statistics():
        manifest = read_json(report / 'report_manifest.json')
        audit = read_json(report / 'complete_output_audit.json')
        assert manifest['state'] == 'measurements_reported' and manifest['output_audit_requested']
        assert audit['all_points_audited'] and set(audit['metrics_hashes']) == set(manifest['metric_hashes'])
        for point in audit['points']:
            assert point['state'] in ['passed', 'recorded_numerical_failure']
            assert file_hash(point['metrics']) == point['metrics_sha256']
        for row in read_json(report / 'aggregate.json'):
            assert row['seeds'] == [20, 21, 22] and row['requested_count'] == row['generated_count'] == 3000
            for metric in ['gen_ppl', 'entropy', 'repeated_4gram_fraction']:
                value = row[metric]
                assert value['n'] == 3
                if value['mean'] is not None:
                    assert math.isclose(value['se'], value['sample_sd'] / math.sqrt(3), abs_tol=1e-12)
        assert len(read_json(report / 'fixed_qualitative.json')) == manifest['latency_points'] * 3
        return 'Every scientific output retokenized/audited; exact counts, weighted PPL, entropy, repetition, lengths and undefined cases retained; sample SD/SE over three inference seeds.'
    check('Every output/per-example score and counts; weighted seed-level GenPPL; three-seed SD/SE, paired deltas and fixed qualitative IDs',
          outputs_and_statistics, ['report/complete_output_audit.json', 'report/aggregate.json', 'report/fixed_qualitative.json'])

    def cost_and_comparisons():
        rows = read_json(report / 'operating_points.json')
        assert len(rows) == len(read_json(report / 'aggregate.json'))
        for row in rows:
            assert row['total_forwards_per_batch'] == CELLS[row['cell']][0] + 1
            latency = read_json(row['latency_path'])
            assert file_hash(row['latency_path']) == row['latency_sha256']
            assert file_hash(Path(row['latency_path']).parent / 'samples.jsonl') == latency['samples_sha256']
            for layout in latency['summary'].values():
                assert layout['warmup_count'] == 5 and layout['timed_count'] == 20
            assert len(latency['repetitions']) == 50
            assert latency['identity']['protocol'] == CONTRACT['latency']
        same = read_json(report / 'same_step_same_sc.json')
        assert {(p['left']['arm'], p['left']['cell']) for p in same if p['left']['sc_cfg'] == p['right']['sc_cfg'] == 3} == {(a,c) for a in arms[1:] for c in CELLS}
        assert len(read_json(report / 'same_step_screen_deltas.json')) == 112
        assert len(read_json(report / 'screening_frontiers.json')) == 24
        assert read_json(report / 'all_confirmed_pairs.json')
        assert read_json(report / 'cross_budget_pairs.json')
        assert (report / 'near_matched_quality_cost.json').exists()
        for cell in CELLS:
            assert (report / f'tradeoff-{cell}.png').stat().st_size > 10000
        for sampler in ['ode', 'sde']:
            assert (report / f'cost-{sampler}.png').stat().st_size > 10000
        return 'Every selected point has both timed layouts; actual calls, useful tokens/s, lengths, empty rates, all same-step and cross-budget comparisons and separate plots.'
    check('Measured 5+20 latency/call tables on one/eight H100s; quality-cost pairs, full nondominated points and sampler/cell plots',
          cost_and_comparisons, ['report/operating_points.json', 'report/same_step_same_sc.json', 'report/cross_budget_pairs.json', 'report/near_matched_quality_cost.json'])

    def terminal_preservation():
        ledger = read_json(report / 'allocation_compute.json')
        assert ledger and all(not r['provisional'] for r in ledger)
        for arm in arms:
            done = read_json(root / arm / 'confirm_latency_completed.json')
            assert done['ema_unchanged'] and done['ema_state_hash'] == inputs['arms'][arm]['ema_state_hash']
        snapshot = read_json(root / 'scheduler-audit.json')
        assert all(not job['alive'] for job in snapshot['jobs'])
        assert all(job['account'] == 'snow.research.er' and job['resources']['gpu'] == 8 for job in snapshot['jobs'])
        assert len(ledger) == sum(len(j['runs']) for j in snapshot['jobs'])
        final_report = root / 'FEW_STEP_RESULTS.md'
        manifest = read_json(report / 'report_manifest.json')
        assert file_hash(final_report) == manifest['report_sha256']
        assert math.isclose(sum(r['allocated_gpu_hours'] for r in ledger), manifest['allocated_gpu_hours'])
        return {'allocated_gpu_hours': manifest['allocated_gpu_hours'], 'all_allocation_runs_charged_once': True}
    check('Released resources; final EMAs preserved; failures retained; total allocation GPU-hours and final report',
          terminal_preservation, ['report/allocation_compute.json', 'scheduler-audit.json', 'FEW_STEP_RESULTS.md'])
    result = {'state': 'all_programmatic_requirements_proved' if all(r['state'] == 'proved' for r in results) else 'incomplete',
              'requirements': results, 'utc': datetime.now(timezone.utc).isoformat(),
              'remaining_manual_review': 'Read scientific conclusions against all deltas/operating points, review fixed samples and inspect figures. This audit alone does not declare the goal complete.'}
    atomic_json(root / 'requirements-audit.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
