"""Verify trial attribution, missing evidence, and corrected-score accounting."""
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS))
spec = importlib.util.spec_from_file_location('rescore_phase2_gpqa', TOOLS / 'rescore_phase2_gpqa.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def evidence():
    return {
        'manifest': SimpleNamespace(
            document={'task': 'gpqa_diamond', 'examples': [{'example_id': 'a'}, {'example_id': 'b'}]},
            references={'a': {'answer': 'A'}, 'b': {'answer': 'B'}},
        ),
        'record': {'results': {'generated_texts': ['**Final answer:** A', 'Final answer: B'], 'errors': ['', 'request failed']}},
        'config': {'batch': 8}, 'latency': 999, 'old_accuracy': 0,
    }


def test_attempt_id_selects_correct_trial_and_failures_count_in_denominator():
    row = module.score_trial({
        'trial': 7, 'state': 'COMPLETE', 'attrs': {
            'config': {'batch': 8},
            'measurement': {'execution': {'attempt_id': 'right'}, 'p95_e2e_latency_ms': 123},
            'dataset_v4': {'quality': {'accuracy': 0.25}},
        },
    }, {'right': evidence(), 'wrong': evidence()})
    assert row['fixed_score'] == 0.5
    assert row['bad_score'] == 0.25
    assert row['p95e2e_latency_ms'] == 123
    assert row['trial'] == 7


def test_ambiguous_configuration_is_not_assigned_another_trials_answers():
    row = module.score_trial({'trial': 1, 'state': 'FAIL', 'attrs': {'config': {'batch': 8}}}, {
        'a': evidence(), 'b': evidence(),
    })
    assert row['fixed_score'] is None
    assert row['note'] == 'ambiguous config'


def test_missing_responses_remain_unavailable_not_zero():
    item = evidence()
    item['record']['results']['generated_texts'] = None
    row = module.score_trial({'trial': 2, 'state': 'COMPLETE', 'attrs': {'execution': {'attempt_id': 'a'}}}, {'a': item})
    assert row['fixed_score'] is None
    assert row['note'] == 'responses not saved'
