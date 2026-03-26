"""Tests for data model classes."""

from __future__ import annotations

import pytest

from socialomni.categories import Domain, Subcategory
from socialomni.data_model import (
    BenchmarkDataset,
    GenerationSample,
    JudgeScore,
    ModelPrediction,
    PerceptionSample,
    VideoClip,
)


def _make_clip(
    video_id: str = "v001",
    is_consistent: bool = True,
    domain: Domain = Domain.ENTERTAINMENT,
    subcategory: Subcategory = Subcategory.ENTERTAINMENT,
) -> VideoClip:
    return VideoClip(
        video_id=video_id,
        domain=domain,
        subcategory=subcategory,
        duration=30.0,
        is_consistent=is_consistent,
        speakers=["Alice", "Bob"],
    )


class TestVideoClip:
    def test_creation(self) -> None:
        clip = _make_clip()
        assert clip.video_id == "v001"
        assert clip.domain == Domain.ENTERTAINMENT
        assert clip.subcategory == Subcategory.ENTERTAINMENT
        assert clip.duration == 30.0
        assert clip.is_consistent is True

    def test_string_coercion(self) -> None:
        clip = VideoClip(
            video_id="v002",
            domain="Entertainment",  # type: ignore[arg-type]
            subcategory="Sports",  # type: ignore[arg-type]
            duration=20.0,
            is_consistent=False,
        )
        assert clip.domain == Domain.ENTERTAINMENT
        assert clip.subcategory == Subcategory.SPORTS

    def test_serialization_round_trip(self) -> None:
        clip = _make_clip()
        d = clip.to_dict()
        clip2 = VideoClip.from_dict(d)
        assert clip2.video_id == clip.video_id
        assert clip2.domain == clip.domain
        assert clip2.subcategory == clip.subcategory
        assert clip2.duration == clip.duration
        assert clip2.is_consistent == clip.is_consistent
        assert clip2.speakers == clip.speakers


class TestPerceptionSample:
    def test_creation(self) -> None:
        sample = PerceptionSample(
            clip=_make_clip(),
            timestamp=5.0,
            options=["Alice", "Bob", "Charlie", "Diana"],
            ground_truth="A",
            is_consistent=True,
            sample_id="p001",
        )
        assert sample.ground_truth == "A"
        assert len(sample.options) == 4

    def test_wrong_option_count_raises(self) -> None:
        with pytest.raises(ValueError, match="Exactly 4 options"):
            PerceptionSample(
                clip=_make_clip(),
                timestamp=5.0,
                options=["Alice", "Bob"],
                ground_truth="A",
                is_consistent=True,
            )

    def test_invalid_ground_truth_raises(self) -> None:
        with pytest.raises(ValueError, match="ground_truth must be A/B/C/D"):
            PerceptionSample(
                clip=_make_clip(),
                timestamp=5.0,
                options=["Alice", "Bob", "Charlie", "Diana"],
                ground_truth="E",
                is_consistent=True,
            )

    def test_serialization_round_trip(self) -> None:
        sample = PerceptionSample(
            clip=_make_clip(),
            timestamp=5.0,
            options=["Alice", "Bob", "Charlie", "Diana"],
            ground_truth="B",
            is_consistent=True,
            sample_id="p001",
        )
        d = sample.to_dict()
        sample2 = PerceptionSample.from_dict(d)
        assert sample2.ground_truth == sample.ground_truth
        assert sample2.sample_id == sample.sample_id
        assert sample2.options == sample.options


class TestJudgeScore:
    def test_valid_scores(self) -> None:
        for score in [25, 50, 75, 100]:
            js = JudgeScore("judge1", score)
            assert js.score == score

    def test_invalid_score_raises(self) -> None:
        with pytest.raises(ValueError, match="Score must be in"):
            JudgeScore("judge1", 60)


class TestModelPrediction:
    def test_serialization_round_trip(self) -> None:
        pred = ModelPrediction(
            model_name="gpt4o",
            sample_id="s1",
            prediction="A",
            entry_time=10.5,
            response_text="Hello",
        )
        d = pred.to_dict()
        pred2 = ModelPrediction.from_dict(d)
        assert pred2.model_name == pred.model_name
        assert pred2.prediction == pred.prediction
        assert pred2.entry_time == pred.entry_time
        assert pred2.response_text == pred.response_text


class TestBenchmarkDataset:
    def _make_dataset(self) -> BenchmarkDataset:
        p1 = PerceptionSample(
            clip=_make_clip("v1", True, Domain.ENTERTAINMENT, Subcategory.SPORTS),
            timestamp=5.0,
            options=["A1", "A2", "A3", "A4"],
            ground_truth="A",
            is_consistent=True,
            sample_id="p1",
        )
        p2 = PerceptionSample(
            clip=_make_clip("v2", False, Domain.PROFESSIONAL, Subcategory.BUSINESS),
            timestamp=3.0,
            options=["B1", "B2", "B3", "B4"],
            ground_truth="B",
            is_consistent=False,
            sample_id="p2",
        )
        g1 = GenerationSample(
            clip=_make_clip("v3", True, Domain.ENTERTAINMENT, Subcategory.SPORTS),
            ground_truth_timestamp=10.0,
            candidate_speaker="Alice",
            sample_id="g1",
        )
        return BenchmarkDataset(
            perception_samples=[p1, p2],
            generation_samples=[g1],
        )

    def test_counts(self) -> None:
        ds = self._make_dataset()
        assert ds.num_perception == 2
        assert ds.num_generation == 1
        assert ds.num_consistent == 1
        assert ds.num_inconsistent == 1

    def test_filter_by_domain(self) -> None:
        ds = self._make_dataset()
        ent = ds.filter_by_domain(Domain.ENTERTAINMENT)
        assert ent.num_perception == 1
        assert ent.num_generation == 1

        pro = ds.filter_by_domain(Domain.PROFESSIONAL)
        assert pro.num_perception == 1
        assert pro.num_generation == 0

    def test_filter_by_subcategory(self) -> None:
        ds = self._make_dataset()
        sports = ds.filter_by_subcategory(Subcategory.SPORTS)
        assert sports.num_perception == 1
        assert sports.num_generation == 1

    def test_filter_perception_by_consistency(self) -> None:
        ds = self._make_dataset()
        cons = ds.filter_perception_by_consistency(True)
        assert len(cons) == 1
        incons = ds.filter_perception_by_consistency(False)
        assert len(incons) == 1

    def test_stats(self) -> None:
        ds = self._make_dataset()
        stats = ds.stats()
        assert stats["num_perception"] == 2
        assert stats["num_generation"] == 1
        assert stats["num_consistent"] == 1
        assert stats["num_inconsistent"] == 1
        assert stats["num_domains"] == 2

    def test_json_round_trip(self) -> None:
        ds = self._make_dataset()
        json_str = ds.to_json()
        ds2 = BenchmarkDataset.from_json(json_str)
        assert ds2.num_perception == ds.num_perception
        assert ds2.num_generation == ds.num_generation
        assert ds2.perception_samples[0].ground_truth == "A"
        assert ds2.generation_samples[0].ground_truth_timestamp == 10.0

    def test_get_domains_present(self) -> None:
        ds = self._make_dataset()
        domains = ds.get_domains_present()
        assert Domain.ENTERTAINMENT in domains
        assert Domain.PROFESSIONAL in domains
        assert Domain.DAILY_LIFE not in domains

    def test_get_subcategories_present(self) -> None:
        ds = self._make_dataset()
        subcats = ds.get_subcategories_present()
        assert Subcategory.SPORTS in subcats
        assert Subcategory.BUSINESS in subcats
