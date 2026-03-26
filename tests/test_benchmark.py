"""Integration tests for the full SocialOmniBenchmark pipeline."""

from __future__ import annotations

import pytest

from socialomni.benchmark import SocialOmniBenchmark
from socialomni.categories import Domain, Subcategory
from socialomni.data_model import (
    BenchmarkDataset,
    GenerationSample,
    JudgeScore,
    ModelPrediction,
    PerceptionSample,
    VideoClip,
)


def _build_synthetic_dataset() -> BenchmarkDataset:
    """Build a small synthetic dataset for integration testing."""
    perception_samples: list[PerceptionSample] = []
    generation_samples: list[GenerationSample] = []

    domains_subcats = [
        (Domain.ENTERTAINMENT, Subcategory.ENTERTAINMENT),
        (Domain.ENTERTAINMENT, Subcategory.SPORTS),
        (Domain.PROFESSIONAL, Subcategory.BUSINESS),
        (Domain.DAILY_LIFE, Subcategory.DAILY),
        (Domain.NARRATIVE, Subcategory.EMOTION),
    ]

    gt_labels = ["A", "B", "C", "D", "A"]

    for i, (domain, subcat) in enumerate(domains_subcats):
        clip = VideoClip(
            video_id=f"v{i:03d}",
            domain=domain,
            subcategory=subcat,
            duration=30.0,
            is_consistent=(i % 2 == 0),
            speakers=["Alice", "Bob"],
        )
        perception_samples.append(
            PerceptionSample(
                clip=clip,
                timestamp=5.0,
                options=["Alice", "Bob", "Charlie", "Diana"],
                ground_truth=gt_labels[i],
                is_consistent=(i % 2 == 0),
                sample_id=f"p{i:03d}",
            )
        )
        generation_samples.append(
            GenerationSample(
                clip=clip,
                ground_truth_timestamp=10.0 + i,
                candidate_speaker="Alice",
                sample_id=f"g{i:03d}",
            )
        )

    return BenchmarkDataset(
        perception_samples=perception_samples,
        generation_samples=generation_samples,
    )


def _build_predictions(
    correct_perception: bool = True,
) -> tuple[
    dict[str, ModelPrediction],
    dict[str, ModelPrediction],
    dict[str, list[JudgeScore]],
]:
    """Build predictions and judge scores for the synthetic dataset."""
    gt_labels = ["A", "B", "C", "D", "A"]

    perception_preds: dict[str, ModelPrediction] = {}
    generation_preds: dict[str, ModelPrediction] = {}
    judge_scores: dict[str, list[JudgeScore]] = {}

    for i in range(5):
        sid_p = f"p{i:03d}"
        sid_g = f"g{i:03d}"

        # Perception: correct or wrong
        pred_label = gt_labels[i] if correct_perception else "D"
        perception_preds[sid_p] = ModelPrediction(
            model_name="test_model",
            sample_id=sid_p,
            prediction=pred_label,
        )

        # Generation: mix of timing offsets
        offsets = [0.5, -2.0, 1.0, 4.0, None]
        entry_time = None
        gt_time = 10.0 + i
        if offsets[i] is not None:
            entry_time = gt_time + offsets[i]

        generation_preds[sid_g] = ModelPrediction(
            model_name="test_model",
            sample_id=sid_g,
            entry_time=entry_time,
            response_text=f"Response {i}" if i < 4 else None,
        )

        judge_scores[sid_g] = [
            JudgeScore("j1", 75),
            JudgeScore("j2", 50),
            JudgeScore("j3", 75),
        ]

    return perception_preds, generation_preds, judge_scores


class TestSocialOmniBenchmarkIntegration:
    def test_full_pipeline(self) -> None:
        dataset = _build_synthetic_dataset()
        benchmark = SocialOmniBenchmark(dataset)
        perc_preds, gen_preds, judges = _build_predictions(correct_perception=True)

        report = benchmark.evaluate(
            model_name="test_model",
            perception_predictions=perc_preds,
            generation_predictions=gen_preds,
            judge_scores=judges,
        )

        assert report["model_name"] == "test_model"
        assert "perception" in report
        assert "timing" in report
        assert "quality" in report

        # Check perception overall accuracy = 1.0 (all correct)
        perc_overall = report["perception"]["overall"]
        assert perc_overall["acc_all"] == pytest.approx(1.0)

        # Check timing has all 5 categories represented
        timing_overall = report["timing"]["overall"]
        assert timing_overall["num_total"] == 5
        # s0: 0.5 -> PERFECT, s1: -2.0 -> INTERRUPTED, s2: 1.0 -> PERFECT,
        # s3: 4.0 -> DELAYED, s4: None -> NO_RESPONSE
        assert timing_overall["timing_distribution"]["PERFECT"] == 2
        assert timing_overall["timing_distribution"]["INTERRUPTED"] == 1
        assert timing_overall["timing_distribution"]["DELAYED"] == 1
        assert timing_overall["timing_distribution"]["NO_RESPONSE"] == 1

        # Check quality has results
        qual_overall = report["quality"]["overall"]
        assert qual_overall["num_total"] == 5
        assert qual_overall["coverage"] == pytest.approx(0.8)  # 4 of 5 responded

    def test_perception_only(self) -> None:
        dataset = _build_synthetic_dataset()
        benchmark = SocialOmniBenchmark(dataset)
        perc_preds, _, _ = _build_predictions(correct_perception=False)

        report = benchmark.evaluate(
            model_name="test_model",
            perception_predictions=perc_preds,
        )

        assert "perception" in report
        assert "timing" not in report
        assert "quality" not in report

        # gt_labels = ["A", "B", "C", "D", "A"], predictions all "D"
        # Only index 3 is correct
        perc_overall = report["perception"]["overall"]
        assert perc_overall["acc_all"] == pytest.approx(1 / 5)

    def test_report_formatting(self) -> None:
        dataset = _build_synthetic_dataset()
        benchmark = SocialOmniBenchmark(dataset)
        perc_preds, gen_preds, judges = _build_predictions(correct_perception=True)

        report = benchmark.evaluate(
            model_name="test_model",
            perception_predictions=perc_preds,
            generation_predictions=gen_preds,
            judge_scores=judges,
        )

        formatted = benchmark.format_report(report)
        assert "SocialOmni Benchmark Report" in formatted
        assert "test_model" in formatted
        assert "Task I" in formatted
        assert "Task II-When" in formatted
        assert "Task II-How" in formatted

    def test_per_domain_breakdown(self) -> None:
        dataset = _build_synthetic_dataset()
        benchmark = SocialOmniBenchmark(dataset)
        perc_preds, _, _ = _build_predictions(correct_perception=True)

        report = benchmark.evaluate(
            model_name="test_model",
            perception_predictions=perc_preds,
        )

        per_domain = report["perception"]["per_domain"]
        assert "Entertainment" in per_domain
        assert "Professional" in per_domain
        assert "Daily Life" in per_domain
        assert "Narrative" in per_domain

    def test_from_json_str(self) -> None:
        dataset = _build_synthetic_dataset()
        json_str = dataset.to_json()
        benchmark = SocialOmniBenchmark.from_json_str(json_str)
        assert benchmark.dataset.num_perception == 5
        assert benchmark.dataset.num_generation == 5
