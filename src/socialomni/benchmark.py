"""SocialOmniBenchmark: orchestration class for running the full benchmark.

Loads datasets, runs evaluation for all three dimensions (Who, When, How),
and produces summary reports with per-domain and per-subcategory breakdowns.
"""

from __future__ import annotations

import json
from typing import Any

from socialomni.categories import (
    ALL_DOMAINS,
    ALL_SUBCATEGORIES,
)
from socialomni.data_model import (
    BenchmarkDataset,
    JudgeScore,
    ModelPrediction,
)
from socialomni.evaluation import (
    evaluate_perception,
    evaluate_response_quality,
    evaluate_timing,
)


class SocialOmniBenchmark:
    """Orchestrates the full SocialOmni benchmark evaluation.

    Usage:
        benchmark = SocialOmniBenchmark(dataset)
        report = benchmark.evaluate(
            model_name="GPT-4o",
            perception_predictions=pred_dict,
            generation_predictions=gen_pred_dict,
            judge_scores=judge_dict,
        )
    """

    def __init__(self, dataset: BenchmarkDataset) -> None:
        self.dataset = dataset

    @classmethod
    def from_json_file(cls, path: str) -> SocialOmniBenchmark:
        """Load a benchmark dataset from a JSON file."""
        with open(path) as f:
            data = json.load(f)
        dataset = BenchmarkDataset.from_dict(data)
        return cls(dataset)

    @classmethod
    def from_json_str(cls, json_str: str) -> SocialOmniBenchmark:
        """Load a benchmark dataset from a JSON string."""
        dataset = BenchmarkDataset.from_json(json_str)
        return cls(dataset)

    def evaluate(
        self,
        model_name: str,
        perception_predictions: dict[str, ModelPrediction] | None = None,
        generation_predictions: dict[str, ModelPrediction] | None = None,
        judge_scores: dict[str, list[JudgeScore]] | None = None,
        timing_thresholds: tuple[float, float, float] = (1.0, 2.0, 5.0),
    ) -> dict[str, Any]:
        """Run the full benchmark evaluation and return a summary report.

        Args:
            model_name: Name of the model being evaluated.
            perception_predictions: Predictions for Task I (Who).
            generation_predictions: Predictions for Task II (When/How).
            judge_scores: Judge scores for Task II (How).
            timing_thresholds: Thresholds for timing classification.

        Returns:
            A dictionary containing the full evaluation report.
        """
        report: dict[str, Any] = {
            "model_name": model_name,
            "dataset_stats": self.dataset.stats(),
        }

        # Task I: Who (Perception)
        if perception_predictions is not None:
            perception_result = self._evaluate_perception(perception_predictions)
            report["perception"] = perception_result

        # Task II: When (Timing)
        if generation_predictions is not None:
            timing_result = self._evaluate_timing(
                generation_predictions, timing_thresholds
            )
            report["timing"] = timing_result

        # Task II: How (Quality)
        if generation_predictions is not None and judge_scores is not None:
            quality_result = self._evaluate_quality(
                generation_predictions, judge_scores
            )
            report["quality"] = quality_result

        return report

    def _evaluate_perception(
        self,
        predictions: dict[str, ModelPrediction],
    ) -> dict[str, Any]:
        """Evaluate perception with overall and per-domain/subcategory breakdowns."""
        samples = self.dataset.perception_samples

        # Overall
        overall = evaluate_perception(samples, predictions)
        result: dict[str, Any] = {"overall": overall.to_dict()}

        # Per-domain breakdown
        per_domain: dict[str, Any] = {}
        for domain in ALL_DOMAINS:
            domain_samples = [
                s for s in samples if s.clip.domain == domain
            ]
            if domain_samples:
                domain_result = evaluate_perception(domain_samples, predictions)
                per_domain[domain.value] = domain_result.to_dict()
        result["per_domain"] = per_domain

        # Per-subcategory breakdown
        per_subcat: dict[str, Any] = {}
        for subcat in ALL_SUBCATEGORIES:
            subcat_samples = [
                s for s in samples if s.clip.subcategory == subcat
            ]
            if subcat_samples:
                subcat_result = evaluate_perception(subcat_samples, predictions)
                per_subcat[subcat.value] = subcat_result.to_dict()
        result["per_subcategory"] = per_subcat

        return result

    def _evaluate_timing(
        self,
        predictions: dict[str, ModelPrediction],
        thresholds: tuple[float, float, float],
    ) -> dict[str, Any]:
        """Evaluate timing with overall and per-domain/subcategory breakdowns."""
        samples = self.dataset.generation_samples

        # Overall
        overall = evaluate_timing(samples, predictions, thresholds)
        result: dict[str, Any] = {"overall": overall.to_dict()}

        # Per-domain breakdown
        per_domain: dict[str, Any] = {}
        for domain in ALL_DOMAINS:
            domain_samples = [
                s for s in samples if s.clip.domain == domain
            ]
            if domain_samples:
                domain_result = evaluate_timing(
                    domain_samples, predictions, thresholds
                )
                per_domain[domain.value] = domain_result.to_dict()
        result["per_domain"] = per_domain

        # Per-subcategory breakdown
        per_subcat: dict[str, Any] = {}
        for subcat in ALL_SUBCATEGORIES:
            subcat_samples = [
                s for s in samples if s.clip.subcategory == subcat
            ]
            if subcat_samples:
                subcat_result = evaluate_timing(
                    subcat_samples, predictions, thresholds
                )
                per_subcat[subcat.value] = subcat_result.to_dict()
        result["per_subcategory"] = per_subcat

        return result

    def _evaluate_quality(
        self,
        predictions: dict[str, ModelPrediction],
        judge_scores: dict[str, list[JudgeScore]],
    ) -> dict[str, Any]:
        """Evaluate response quality overall."""
        overall = evaluate_response_quality(predictions, judge_scores)
        return {"overall": overall.to_dict()}

    def format_report(self, report: dict[str, Any]) -> str:
        """Format a report dictionary as a human-readable string."""
        lines: list[str] = []
        lines.append(f"SocialOmni Benchmark Report: {report['model_name']}")
        lines.append("=" * 60)

        # Dataset stats
        stats = report.get("dataset_stats", {})
        lines.append(
            f"Dataset: {stats.get('num_perception', 0)} perception + "
            f"{stats.get('num_generation', 0)} generation samples"
        )
        lines.append(
            f"  Consistent: {stats.get('num_consistent', 0)}, "
            f"Inconsistent: {stats.get('num_inconsistent', 0)}"
        )
        lines.append("")

        # Task I: Perception
        if "perception" in report:
            perc = report["perception"]
            overall = perc.get("overall", {})
            lines.append("Task I: Who (Perception)")
            lines.append("-" * 40)
            lines.append(f"  Accuracy (all):          {overall.get('acc_all', 0):.4f}")
            lines.append(
                f"  Accuracy (consistent):   {overall.get('acc_cons', 0):.4f}"
            )
            lines.append(
                f"  Accuracy (inconsistent): {overall.get('acc_incons', 0):.4f}"
            )
            lines.append(
                f"  Delta_cons:              {overall.get('delta_cons', 0):.4f}"
            )
            lines.append(f"  Macro-F1:                {overall.get('macro_f1', 0):.4f}")

            per_domain = perc.get("per_domain", {})
            if per_domain:
                lines.append("  Per-domain:")
                for domain_name, domain_data in per_domain.items():
                    lines.append(
                        f"    {domain_name:15s} Acc={domain_data['acc_all']:.4f} "
                        f"F1={domain_data['macro_f1']:.4f}"
                    )
            lines.append("")

        # Task II: When (Timing)
        if "timing" in report:
            timing = report["timing"]
            overall = timing.get("overall", {})
            lines.append("Task II-When: Turn-Taking Timing")
            lines.append("-" * 40)
            lines.append(
                f"  On-time rate:  {overall.get('on_time_rate', 0):.4f}"
            )
            mean_off = overall.get("mean_offset")
            if mean_off is not None:
                lines.append(f"  Mean offset:   {mean_off:.2f}s")
            else:
                lines.append("  Mean offset:   N/A")

            dist = overall.get("timing_distribution", {})
            if dist:
                lines.append("  Distribution:")
                for cat, count in dist.items():
                    lines.append(f"    {cat:14s} {count}")

            collapsed = overall.get("collapsed_distribution", {})
            if collapsed:
                lines.append("  Collapsed (E/O/L):")
                for cat, count in collapsed.items():
                    lines.append(f"    {cat}: {count}")
            lines.append("")

        # Task II: How (Quality)
        if "quality" in report:
            qual = report["quality"]
            overall = qual.get("overall", {})
            lines.append("Task II-How: Response Quality")
            lines.append("-" * 40)
            lines.append(f"  Score_how:  {overall.get('score_how', 0):.2f}")
            lines.append(f"  Coverage:   {overall.get('coverage', 0):.4f}")
            lines.append(f"  R_gap:      {overall.get('r_gap', 0):.4f}")
            lines.append("")

        return "\n".join(lines)
