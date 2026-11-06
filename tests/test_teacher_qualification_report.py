import copy

import pytest

from teacher_qualification.report import paired_summary, utility_gates, wilson


def test_ties_get_descriptive_half_credit_but_not_conservative_gate_credit():
    result = paired_summary([1., 0., 0., -1.])
    assert result["win_rate"] == .5
    assert result["strict_win_rate"] == .25
    assert result["wilson_95_strict"] == wilson(1, 4)


def test_wilson_extremes_and_reference_value():
    assert wilson(0, 100)[0] == pytest.approx(0., abs=1e-15)
    assert wilson(100, 100)[1] == pytest.approx(1.)
    assert wilson(90, 100) == pytest.approx([0.8256343385, 0.9447708629])


def passing_groups():
    value = {"replacement10": {"median": 1.}, "replacement30": {"median": 2.},
             "replacement60": {"median": 3., "strict_win_rate": 1., "wilson_95_strict": wilson(256, 256)},
             "permutation": {"strict_win_rate": 1., "wilson_95_strict": wilson(256, 256)}}
    return {f"{domain}/{band}": {"teacher": copy.deepcopy(value)} for domain in ("c4", "owt") for band in ("all", 64, 128, 256, 568)}


def thresholds():
    return {"c4_replacement60_win_rate": .9, "c4_replacement60_wilson_lower": .85,
            "c4_permutation_win_rate": .8, "c4_permutation_wilson_lower": .75,
            "band_replacement60_win_rate": .8, "band_permutation_win_rate": .7}


def test_owt_length_floor_cannot_be_hidden_by_pooled_c4_success():
    groups = passing_groups()
    assert all(g["passed"] for g in utility_gates(groups, thresholds()).values())
    groups["owt/568"]["teacher"]["permutation"]["strict_win_rate"] = 11 / 16
    failures = [k for k, v in utility_gates(groups, thresholds()).items() if not v["passed"]]
    assert failures == ["owt/568/permutation"]


def test_positive_but_decreasing_median_gaps_do_not_pass():
    groups = passing_groups()
    groups["c4/all"]["teacher"]["replacement30"]["median"] = .5
    assert not utility_gates(groups, thresholds())["c4/positive_nondecreasing_replacement_medians"]["passed"]
