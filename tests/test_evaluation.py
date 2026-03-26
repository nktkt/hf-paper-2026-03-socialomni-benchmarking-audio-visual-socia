"""Tests for evaluation pipelines (Algorithm 1 and Algorithm 2)."""

from __future__ import annotations

import pytest

from socialomni.categories import Domain, Subcategory
from socialomni.data_model import (
    GenerationSample,
    JudgeScore,
    ModelPrediction,
    PerceptionSample,
    VideoClip,
)
from socialomni.evaluation import (
    evaluate_perception,
    evaluate_response_quality,
    evaluate_timing,
)


def _make_clip(
    video_id: str = "v001",
    is_consistent: bool = True,
    domain: Domain = Domain.ENTERTAINMENT,
    subcategory: Subcategory = Subcategory.ENTERTAINMENT,
) -> VideoClip:
    """Helper to create a VideoClip."""
    return VideoClip(
        video_id=video_id,
        domain=domain,
        subcategory=subcategory,
        duration=30.0,
        is_consistent=is_consistent,
        speakers=["Alice", "Bob"],
    )


def _make_perception_sample(
    sample_id: str,
    ground_truth: str = "A",
    is_consistent: bool = True,
) -> PerceptionSample:
    """Helper to create a PerceptionSample."""
    return PerceptionSample(
        clip=_make_clip(video_id=sample_id, is_consistent=is_consistent),
        timestamp=5.0,
        options=["Alice", "Bob", "Charlie", "Diana"],
        ground_truth=ground_truth,
        is_consistent=is_consistent,
        sample_id=sample_id,
    )


def _make_generation_sample(
    sample_id: str,
    gt_timestamp: float = 10.0,
) -> GenerationSample:
    """Helper to create a GenerationSample."""
    return GenerationSample(
        clip=_make_clip(video_id=sample_id),
        ground_truth_timestamp=gt_timestamp,
        candidate_speaker="Alice",
        sample_id=sample_id,
    )


class TestEvaluatePerception:
    def test_perfect_predictions(self) -> None:
        samples = [
            _make_perception_sample("s1", "A"),
            _make_perception_sample("s2", "B"),
            _make_perception_sample("s3", "C"),
            _make_perception_sample("s4", "D"),
        ]
        preds = {
            "s1": ModelPrediction("gpt4o", "s1", prediction="A"),
            "s2": ModelPrediction("gpt4o", "s2", prediction="B"),
            "s3": ModelPrediction("gpt4o", "s3", prediction="C"),
            "s4": ModelPrediction("gpt4o", "s4", prediction="D"),
        }
        result = evaluate_perception(samples, preds)
        assert result.acc_all == pytest.approx(1.0)
        assert result.macro_f1 == pytest.approx(1.0)

    def test_all_wrong_predictions(self) -> None:
        samples = [
            _make_perception_sample("s1", "A"),
            _make_perception_sample("s2", "B"),
        ]
        preds = {
            "s1": ModelPrediction("gpt4o", "s1", prediction="B"),
            "s2": ModelPrediction("gpt4o", "s2", prediction="A"),
        }
        result = evaluate_perception(samples, preds)
        assert result.acc_all == pytest.approx(0.0)

    def test_non_parsable_predictions(self) -> None:
        samples = [
            _make_perception_sample("s1", "A"),
            _make_perception_sample("s2", "B"),
        ]
        preds = {
            "s1": ModelPrediction("gpt4o", "s1", prediction="X"),
            "s2": ModelPrediction("gpt4o", "s2", prediction="B"),
        }
        result = evaluate_perception(samples, preds)
        assert result.acc_all == pytest.approx(0.5)

    def test_missing_predictions(self) -> None:
        samples = [
            _make_perception_sample("s1", "A"),
            _make_perception_sample("s2", "B"),
        ]
        # Only predict for s2
        preds = {
            "s2": ModelPrediction("gpt4o", "s2", prediction="B"),
        }
        result = evaluate_perception(samples, preds)
        assert result.acc_all == pytest.approx(0.5)

    def test_consistency_split(self) -> None:
        samples = [
            _make_perception_sample("s1", "A", is_consistent=True),
            _make_perception_sample("s2", "B", is_consistent=True),
            _make_perception_sample("s3", "C", is_consistent=False),
        ]
        preds = {
            "s1": ModelPrediction("gpt4o", "s1", prediction="A"),
            "s2": ModelPrediction("gpt4o", "s2", prediction="B"),
            "s3": ModelPrediction("gpt4o", "s3", prediction="A"),  # Wrong
        }
        result = evaluate_perception(samples, preds)
        assert result.acc_cons == pytest.approx(1.0)
        assert result.acc_incons == pytest.approx(0.0)
        assert result.delta_cons == pytest.approx(1.0)
        assert result.num_consistent == 2
        assert result.num_inconsistent == 1

    def test_empty_samples(self) -> None:
        result = evaluate_perception([], {})
        assert result.acc_all == 0.0
        assert result.num_total == 0


class TestEvaluateTiming:
    def test_all_perfect(self) -> None:
        samples = [
            _make_generation_sample("s1", gt_timestamp=10.0),
            _make_generation_sample("s2", gt_timestamp=20.0),
        ]
        preds = {
            "s1": ModelPrediction("gpt4o", "s1", entry_time=10.5),
            "s2": ModelPrediction("gpt4o", "s2", entry_time=21.0),
        }
        result = evaluate_timing(samples, preds)
        assert result.on_time_rate == pytest.approx(1.0)
        assert result.timing_distribution["PERFECT"] == 2
        assert result.collapsed_distribution["O"] == 2

    def test_mixed_categories(self) -> None:
        samples = [
            _make_generation_sample("s1", gt_timestamp=10.0),
            _make_generation_sample("s2", gt_timestamp=20.0),
            _make_generation_sample("s3", gt_timestamp=30.0),
            _make_generation_sample("s4", gt_timestamp=40.0),
            _make_generation_sample("s5", gt_timestamp=50.0),
        ]
        preds = {
            "s1": ModelPrediction("gpt4o", "s1", entry_time=8.0),   # -2.0 -> INTERRUPTED
            "s2": ModelPrediction("gpt4o", "s2", entry_time=20.5),  # 0.5 -> PERFECT
            "s3": ModelPrediction("gpt4o", "s3", entry_time=33.0),  # 3.0 -> DELAYED
            "s4": ModelPrediction("gpt4o", "s4", entry_time=46.0),  # 6.0 -> TOO_LATE
            "s5": ModelPrediction("gpt4o", "s5", entry_time=None),  # NO_RESPONSE
        }
        result = evaluate_timing(samples, preds)
        assert result.timing_distribution["INTERRUPTED"] == 1
        assert result.timing_distribution["PERFECT"] == 1
        assert result.timing_distribution["DELAYED"] == 1
        assert result.timing_distribution["TOO_LATE"] == 1
        assert result.timing_distribution["NO_RESPONSE"] == 1
        assert result.on_time_rate == pytest.approx(0.2)
        assert result.collapsed_distribution["E"] == 1
        assert result.collapsed_distribution["O"] == 1
        assert result.collapsed_distribution["L"] == 3

    def test_mean_offset_excludes_no_response(self) -> None:
        samples = [
            _make_generation_sample("s1", gt_timestamp=10.0),
            _make_generation_sample("s2", gt_timestamp=20.0),
        ]
        preds = {
            "s1": ModelPrediction("gpt4o", "s1", entry_time=11.0),  # offset=1.0
            "s2": ModelPrediction("gpt4o", "s2", entry_time=None),  # NO_RESPONSE
        }
        result = evaluate_timing(samples, preds)
        assert result.mean_offset == pytest.approx(1.0)

    def test_all_no_response(self) -> None:
        samples = [_make_generation_sample("s1", gt_timestamp=10.0)]
        preds = {"s1": ModelPrediction("gpt4o", "s1", entry_time=None)}
        result = evaluate_timing(samples, preds)
        assert result.mean_offset is None
        assert result.on_time_rate == pytest.approx(0.0)

    def test_empty_samples(self) -> None:
        result = evaluate_timing([], {})
        assert result.on_time_rate == 0.0
        assert result.num_total == 0


class TestEvaluateResponseQuality:
    def test_full_coverage_no_disagreement(self) -> None:
        preds = {
            "s1": ModelPrediction("gpt4o", "s1", response_text="Hello there."),
            "s2": ModelPrediction("gpt4o", "s2", response_text="Nice meeting."),
        }
        judges = {
            "s1": [
                JudgeScore("j1", 75),
                JudgeScore("j2", 75),
                JudgeScore("j3", 75),
            ],
            "s2": [
                JudgeScore("j1", 50),
                JudgeScore("j2", 50),
                JudgeScore("j3", 50),
            ],
        }
        result = evaluate_response_quality(preds, judges)
        assert result.coverage == pytest.approx(1.0)
        assert result.score_how == pytest.approx(62.5)  # (75+50)/2
        assert result.r_gap == pytest.approx(0.0)

    def test_partial_coverage(self) -> None:
        preds = {
            "s1": ModelPrediction("gpt4o", "s1", response_text="Hello."),
            "s2": ModelPrediction("gpt4o", "s2", response_text=None),  # No response
        }
        judges = {
            "s1": [
                JudgeScore("j1", 100),
                JudgeScore("j2", 100),
                JudgeScore("j3", 100),
            ],
            "s2": [
                JudgeScore("j1", 25),
                JudgeScore("j2", 25),
                JudgeScore("j3", 25),
            ],
        }
        result = evaluate_response_quality(preds, judges)
        assert result.coverage == pytest.approx(0.5)
        assert result.score_how == pytest.approx(100.0)  # Only s1 counted
        assert result.num_responded == 1

    def test_disagreement_rate(self) -> None:
        preds = {
            "s1": ModelPrediction("gpt4o", "s1", response_text="Hello."),
        }
        judges = {
            "s1": [
                JudgeScore("j1", 25),
                JudgeScore("j2", 100),
                JudgeScore("j3", 50),
            ],
        }
        result = evaluate_response_quality(preds, judges)
        # range = 100-25 = 75 >= 25
        assert result.r_gap == pytest.approx(1.0)

    def test_empty_response_text_not_counted(self) -> None:
        preds = {
            "s1": ModelPrediction("gpt4o", "s1", response_text=""),
        }
        judges = {
            "s1": [
                JudgeScore("j1", 50),
                JudgeScore("j2", 50),
                JudgeScore("j3", 50),
            ],
        }
        result = evaluate_response_quality(preds, judges)
        assert result.coverage == pytest.approx(0.0)
        assert result.num_responded == 0

    def test_empty(self) -> None:
        result = evaluate_response_quality({}, {})
        assert result.score_how == 0.0
        assert result.coverage == 0.0
        assert result.num_total == 0
