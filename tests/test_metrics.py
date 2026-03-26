"""Tests for individual metric functions."""

from __future__ import annotations

import pytest

from socialomni.metrics import (
    classify_timing,
    collapse_timing,
    compute_how_score,
    consistency_gap,
    coverage,
    judge_disagreement_rate,
    macro_f1,
    on_time_rate,
    timing_offset,
    top1_accuracy,
)


class TestTop1Accuracy:
    def test_perfect_accuracy(self) -> None:
        preds = ["A", "B", "C", "D"]
        gts = ["A", "B", "C", "D"]
        assert top1_accuracy(preds, gts) == 1.0

    def test_zero_accuracy(self) -> None:
        preds = ["B", "C", "D", "A"]
        gts = ["A", "B", "C", "D"]
        assert top1_accuracy(preds, gts) == 0.0

    def test_half_accuracy(self) -> None:
        preds = ["A", "B", "D", "C"]
        gts = ["A", "B", "C", "D"]
        assert top1_accuracy(preds, gts) == 0.5

    def test_non_parsable_treated_as_incorrect(self) -> None:
        preds: list[str | None] = [None, "X", "A", "B"]
        gts = ["A", "B", "A", "B"]
        assert top1_accuracy(preds, gts) == 0.5

    def test_empty_input(self) -> None:
        assert top1_accuracy([], []) == 0.0


class TestMacroF1:
    def test_perfect_f1(self) -> None:
        preds = ["A", "B", "C", "D"]
        gts = ["A", "B", "C", "D"]
        assert macro_f1(preds, gts) == 1.0

    def test_zero_f1_all_wrong(self) -> None:
        # All predictions are class A, ground truths are B, C, D, A
        preds = ["A", "A", "A", "A"]
        gts = ["B", "C", "D", "A"]
        # class A: tp=1, fp=3, fn=0 -> P=1/4, R=1/1, F1=2*(1/4)/(1+1/4)=2/5=0.4
        # class B: tp=0 -> F1=0
        # class C: tp=0 -> F1=0
        # class D: tp=0 -> F1=0
        # macro = (0.4+0+0+0)/4 = 0.1
        assert abs(macro_f1(preds, gts) - 0.1) < 1e-9

    def test_f1_with_non_parsable(self) -> None:
        preds: list[str | None] = [None, "B", "C", "D"]
        gts = ["A", "B", "C", "D"]
        # class A: tp=0, fn=1 -> F1=0
        # class B: tp=1, fp=0, fn=0 -> F1=1.0
        # class C: tp=1, fp=0, fn=0 -> F1=1.0
        # class D: tp=1, fp=0, fn=0 -> F1=1.0
        # macro = (0+1+1+1)/4 = 0.75
        assert abs(macro_f1(preds, gts) - 0.75) < 1e-9

    def test_empty_input(self) -> None:
        assert macro_f1([], []) == 0.0


class TestConsistencyGap:
    def test_positive_gap(self) -> None:
        assert consistency_gap(0.8, 0.5) == pytest.approx(0.3)

    def test_negative_gap(self) -> None:
        assert consistency_gap(0.4, 0.7) == pytest.approx(-0.3)

    def test_zero_gap(self) -> None:
        assert consistency_gap(0.6, 0.6) == pytest.approx(0.0)


class TestTimingOffset:
    def test_positive_offset(self) -> None:
        assert timing_offset(12.0, 10.0) == pytest.approx(2.0)

    def test_negative_offset(self) -> None:
        assert timing_offset(8.0, 10.0) == pytest.approx(-2.0)

    def test_zero_offset(self) -> None:
        assert timing_offset(10.0, 10.0) == pytest.approx(0.0)

    def test_none_returns_none(self) -> None:
        assert timing_offset(None, 10.0) is None


class TestClassifyTiming:
    def test_interrupted(self) -> None:
        assert classify_timing(-1.5) == "INTERRUPTED"

    def test_perfect_lower_bound(self) -> None:
        assert classify_timing(-1.0) == "PERFECT"

    def test_perfect_upper_bound(self) -> None:
        assert classify_timing(2.0) == "PERFECT"

    def test_perfect_zero(self) -> None:
        assert classify_timing(0.0) == "PERFECT"

    def test_delayed(self) -> None:
        assert classify_timing(3.0) == "DELAYED"

    def test_delayed_upper_bound(self) -> None:
        assert classify_timing(5.0) == "DELAYED"

    def test_too_late(self) -> None:
        assert classify_timing(6.0) == "TOO_LATE"

    def test_no_response(self) -> None:
        assert classify_timing(None) == "NO_RESPONSE"

    def test_custom_thresholds(self) -> None:
        # thresholds (2, 3, 7)
        assert classify_timing(-2.5, (2.0, 3.0, 7.0)) == "INTERRUPTED"
        assert classify_timing(-2.0, (2.0, 3.0, 7.0)) == "PERFECT"
        assert classify_timing(3.0, (2.0, 3.0, 7.0)) == "PERFECT"
        assert classify_timing(4.0, (2.0, 3.0, 7.0)) == "DELAYED"
        assert classify_timing(7.0, (2.0, 3.0, 7.0)) == "DELAYED"
        assert classify_timing(8.0, (2.0, 3.0, 7.0)) == "TOO_LATE"


class TestCollapseTiming:
    def test_early(self) -> None:
        assert collapse_timing("INTERRUPTED") == "E"

    def test_on_time(self) -> None:
        assert collapse_timing("PERFECT") == "O"

    def test_late_delayed(self) -> None:
        assert collapse_timing("DELAYED") == "L"

    def test_late_too_late(self) -> None:
        assert collapse_timing("TOO_LATE") == "L"

    def test_late_no_response(self) -> None:
        assert collapse_timing("NO_RESPONSE") == "L"


class TestOnTimeRate:
    def test_all_perfect(self) -> None:
        cats = ["PERFECT", "PERFECT", "PERFECT"]
        assert on_time_rate(cats) == pytest.approx(1.0)

    def test_none_perfect(self) -> None:
        cats = ["INTERRUPTED", "DELAYED", "TOO_LATE", "NO_RESPONSE"]
        assert on_time_rate(cats) == pytest.approx(0.0)

    def test_mixed(self) -> None:
        cats = ["PERFECT", "INTERRUPTED", "PERFECT", "DELAYED"]
        assert on_time_rate(cats) == pytest.approx(0.5)

    def test_empty(self) -> None:
        assert on_time_rate([]) == 0.0


class TestComputeHowScore:
    def test_single_clip(self) -> None:
        # One clip, three judges scoring 50, 75, 100
        # mean = (50+75+100)/3 = 75.0
        assert compute_how_score([[50, 75, 100]]) == pytest.approx(75.0)

    def test_multiple_clips(self) -> None:
        # Clip 1: mean = (25+50+75)/3 = 50.0
        # Clip 2: mean = (75+75+100)/3 = 83.333...
        # Overall = (50 + 83.333)/2 = 66.666...
        scores = [[25, 50, 75], [75, 75, 100]]
        expected = (50.0 + 250.0 / 3.0) / 2.0
        assert compute_how_score(scores) == pytest.approx(expected)

    def test_empty(self) -> None:
        assert compute_how_score([]) == 0.0


class TestCoverage:
    def test_full_coverage(self) -> None:
        assert coverage(10, 10) == pytest.approx(1.0)

    def test_partial_coverage(self) -> None:
        assert coverage(5, 10) == pytest.approx(0.5)

    def test_zero_total(self) -> None:
        assert coverage(0, 0) == 0.0


class TestJudgeDisagreementRate:
    def test_no_disagreement(self) -> None:
        scores = [[75, 75, 75], [50, 50, 50]]
        assert judge_disagreement_rate(scores) == pytest.approx(0.0)

    def test_all_disagree(self) -> None:
        # max-min=50 >= 25 for both
        scores = [[25, 75, 50], [25, 50, 100]]
        assert judge_disagreement_rate(scores) == pytest.approx(1.0)

    def test_partial_disagreement(self) -> None:
        # First clip: range=0, second clip: range=50
        scores = [[50, 50, 50], [25, 75, 50]]
        assert judge_disagreement_rate(scores) == pytest.approx(0.5)

    def test_empty(self) -> None:
        assert judge_disagreement_rate([]) == 0.0

    def test_exact_threshold(self) -> None:
        # range = 25 which is >= 25
        scores = [[50, 75, 50]]
        assert judge_disagreement_rate(scores) == pytest.approx(1.0)

    def test_below_threshold(self) -> None:
        # range = 0 < 25
        scores = [[75, 75, 75]]
        assert judge_disagreement_rate(scores) == pytest.approx(0.0)
