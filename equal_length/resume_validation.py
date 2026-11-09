"""Validate an explicit operational ELF recovery change before launch."""
from pathlib import Path
import xml.etree.ElementTree as ET

from t5_adaptation.common import file_hash, read_json


RUNTIME_FILES = {'src/train.py', 'src/utils/data_utils.py', 'src/configs/config.py'}


def verify(path, release):
    path, release = Path(path), Path(release)
    record = read_json(path)
    assert record['status'] == 'passed_for_data_and_rng_preserving_resume'
    assert record['production_kernel_settings_changed'] is False
    assert set(record['implementation']) == RUNTIME_FILES
    for name, digest in record['implementation'].items():
        assert file_hash(release / name) == digest, name
    for evidence in record['evidence'].values():
        assert file_hash(evidence['path']) == evidence['sha256']
    tests = ET.parse(record['evidence']['cpu_tests']['path']).getroot()
    suites = list(tests) if tests.tag == 'testsuites' else [tests]
    assert sum(int(s.get('tests', 0)) for s in suites) >= 21
    assert all(int(s.get('failures', 0)) == int(s.get('errors', 0)) == 0 for s in suites)
    data = read_json(record['evidence']['real_data']['path'])
    assert data['status'] == 'passed'
    assert set(data['arms']) == {'T5-11B-B', 'T5-11B-C'}
    assert all(len(arm['ranks']) == 8 and arm['global_rng_unchanged'] for arm in data['arms'].values())
    gpu_path = Path(record['evidence']['deterministic_gpu']['path'])
    gpu = read_json(gpu_path)
    assert gpu['status'] == 'passed' and gpu['deterministic_probe'] and gpu['ranks'] == [True] * 8
    for rank in range(8):
        result = read_json(gpu_path.parent / f'rank-{rank}.json')
        assert result['status'] == 'passed' and result['deterministic_probe']
        assert result['records']['reference'] == result['records']['fast']
    for name, digest in record['implementation'].items():
        assert data['implementation'][name] == gpu['implementation'][name] == digest
    baseline = Path(record['original_release'])
    assert baseline.name == 'cac3fdca0708025f87bf97d08797dc7a3a609244'
    # All other ELF/data/model math and configuration files remain identical.
    for source in (baseline / 'src').rglob('*'):
        if source.is_file() and source.suffix in {'.py', '.yml', '.yaml'}:
            relative = source.relative_to(baseline).as_posix()
            if relative not in RUNTIME_FILES:
                assert file_hash(source) == file_hash(release / relative), relative
    return record
