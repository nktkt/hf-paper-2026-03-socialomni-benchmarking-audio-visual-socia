"""Evaluation pipelines for SocialOmni benchmark.

Implements Algorithm 1 (Perception evaluation) and Algorithm 2 (Generation
evaluation) as described in the paper.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from socialomni.data_model import (
    VALID_CHOICES,
    GenerationSample,
    JudgeScore,
    ModelPrediction,
    PerceptionSample,
)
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


@dataclass
class PerceptionResult:
    """Results from Algorithm 1: Perception (Who) evaluation.

    Attributes:
        acc_all: Overall top-1 accuracy across all 2000 clips.
        acc_cons: Accuracy on consistent (AV-match) clips.
        acc_incons: Accuracy on inconsistent (AV-mismatch) clips.
        delta_cons: Consistency gap = acc_cons - acc_incons.
        macro_f1: Macro-averaged F1 across 4 answer classes.
        num_total: Total number of samples evaluated.
        num_consistent: Number of consistent samples.
        num_inconsistent: Number of inconsistent samples.
    """

    acc_all: float
    acc_cons: float
    acc_incons: float
    delta_cons: float
    macro_f1: float
    num_total: int = 0
    num_consistent: int = 0
    num_inconsistent: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a dictionary."""
        return {
            "acc_all": self.acc_all,
            "acc_cons": self.acc_cons,
            "acc_incons": self.acc_incons,
            "delta_cons": self.delta_cons,
            "macro_f1": self.macro_f1,
            "num_total": self.num_total,
            "num_consistent": self.num_consistent,
            "num_inconsistent": self.num_inconsistent,
        }


@dataclass
class TimingResult:
    """Results from Algorithm 2 - When evaluation.

    Attributes:
        timing_distribution: Counts per detailed category.
        collapsed_distribution: Counts per collapsed category (E/O/L).
        on_time_rate: Fraction of PERFECT predictions (primary metric).
        mean_offset: Mean timing offset (excluding NO_RESPONSE).
        num_total: Total number of samples.
    """

    timing_distribution: dict[str, int]
    collapsed_distribution: dict[str, int]
    on_time_rate: float
    mean_offset: float | None
    num_total: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a dictionary."""
        return {
            "timing_distribution": dict(self.timing_distribution),
            "collapsed_distribution": dict(self.collapsed_distribution),
            "on_time_rate": self.on_time_rate,
            "mean_offset": self.mean_offset,
            "num_total": self.num_total,
        }


@dataclass
class QualityResult:
    """Results from Algorithm 2 - How evaluation.

    Attributes:
        score_how: Mean of per-clip 3-judge averages.
        coverage: Fraction of clips with a response.
        r_gap: Fraction of clips where judges disagree by >= 25.
        num_total: Total clips evaluated.
        num_responded: Number of clips with a response.
    """

    score_how: float
    coverage: float
    r_gap: float
    num_total: int = 0
    num_responded: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a dictionary."""
        return {
            "score_how": self.score_how,
            "coverage": self.coverage,
            "r_gap": self.r_gap,
            "num_total": self.num_total,
            "num_responded": self.num_responded,
        }


def _is_parsable(prediction: str | None) -> bool:
    """Check if a prediction is a valid choice."""
    return prediction is not None and prediction in VALID_CHOICES


def evaluate_perception(
    samples: Sequence[PerceptionSample],
    predictions: dict[str, ModelPrediction],
) -> PerceptionResult:
    """Algorithm 1: Evaluate perception (Who) task.

    For each sample, look up the model prediction by sample_id. Non-parsable
    predictions (not in {A, B, C, D}) are treated as incorrect.

    Args:
        samples: The perception samples with ground truth.
        predictions: Mapping from sample_id to ModelPrediction.

    Returns:
        PerceptionResult with all computed metrics.
    """
    if len(samples) == 0:
        return PerceptionResult(
            acc_all=0.0,
            acc_cons=0.0,
            acc_incons=0.0,
            delta_cons=0.0,
            macro_f1=0.0,
            num_total=0,
            num_consistent=0,
            num_inconsistent=0,
        )

    all_preds: list[str | None] = []
    all_gts: list[str] = []
    cons_preds: list[str | None] = []
    cons_gts: list[str] = []
    incons_preds: list[str | None] = []
    incons_gts: list[str] = []

    for sample in samples:
        pred_obj = predictions.get(sample.sample_id)
        pred_val: str | None = None
        if pred_obj is not None:
            raw = pred_obj.prediction
            pred_val = raw if _is_parsable(raw) else None

        gt = sample.ground_truth
        all_preds.append(pred_val)
        all_gts.append(gt)

        if sample.is_consistent:
            cons_preds.append(pred_val)
            cons_gts.append(gt)
        else:
            incons_preds.append(pred_val)
            incons_gts.append(gt)

    acc_all_val = top1_accuracy(all_preds, all_gts)
    acc_cons_val = top1_accuracy(cons_preds, cons_gts)
    acc_incons_val = top1_accuracy(incons_preds, incons_gts)
    delta_cons_val = consistency_gap(acc_cons_val, acc_incons_val)
    macro_f1_val = macro_f1(all_preds, all_gts)

    return PerceptionResult(
        acc_all=acc_all_val,
        acc_cons=acc_cons_val,
        acc_incons=acc_incons_val,
        delta_cons=delta_cons_val,
        macro_f1=macro_f1_val,
        num_total=len(samples),
        num_consistent=len(cons_preds),
        num_inconsistent=len(incons_preds),
    )


def evaluate_timing(
    samples: Sequence[GenerationSample],
    predictions: dict[str, ModelPrediction],
    thresholds: tuple[float, float, float] = (1.0, 2.0, 5.0),
) -> TimingResult:
    """Algorithm 2 - When: Evaluate turn-taking timing.

    For each sample, compute the timing offset and classify into a category.

    Args:
        samples: Generation samples with ground-truth timestamps.
        predictions: Mapping from sample_id to ModelPrediction.
        thresholds: (t1, t2, t3) thresholds for timing classification.

    Returns:
        TimingResult with timing distribution and on-time rate.
    """
    if len(samples) == 0:
        return TimingResult(
            timing_distribution={},
            collapsed_distribution={},
            on_time_rate=0.0,
            mean_offset=None,
            num_total=0,
        )

    categories: list[str] = []
    offsets: list[float] = []

    for sample in samples:
        pred_obj = predictions.get(sample.sample_id)
        entry_time = pred_obj.entry_time if pred_obj is not None else None
        offset = timing_offset(entry_time, sample.ground_truth_timestamp)
        cat = classify_timing(offset, thresholds)
        categories.append(cat)
        if offset is not None:
            offsets.append(offset)

    # Build detailed distribution
    timing_dist: dict[str, int] = {
        "INTERRUPTED": 0,
        "PERFECT": 0,
        "DELAYED": 0,
        "TOO_LATE": 0,
        "NO_RESPONSE": 0,
    }
    for cat in categories:
        timing_dist[cat] = timing_dist.get(cat, 0) + 1

    # Build collapsed distribution (E/O/L)
    collapsed_dist: dict[str, int] = {"E": 0, "O": 0, "L": 0}
    for cat in categories:
        collapsed = collapse_timing(cat)
        collapsed_dist[collapsed] += 1

    on_time = on_time_rate(categories)
    mean_off = sum(offsets) / len(offsets) if offsets else None

    return TimingResult(
        timing_distribution=timing_dist,
        collapsed_distribution=collapsed_dist,
        on_time_rate=on_time,
        mean_offset=mean_off,
        num_total=len(samples),
    )


def evaluate_response_quality(
    predictions: dict[str, ModelPrediction],
    judge_scores: dict[str, list[JudgeScore]],
) -> QualityResult:
    """Algorithm 2 - How: Evaluate response quality.

    For each sample_id in judge_scores, look up whether a response was produced
    (response_text is not None and not empty). Compute Score_how, Coverage,
    and R_gap.

    Args:
        predictions: Mapping from sample_id to ModelPrediction.
        judge_scores: Mapping from sample_id to list of JudgeScore (3 per clip).

    Returns:
        QualityResult with quality metrics.
    """
    total = len(judge_scores)
    if total == 0:
        return QualityResult(
            score_how=0.0,
            coverage=0.0,
            r_gap=0.0,
            num_total=0,
            num_responded=0,
        )

    num_responded = 0
    scores_per_clip: list[list[int]] = []

    for sample_id, judges in judge_scores.items():
        pred_obj = predictions.get(sample_id)
        has_response = (
            pred_obj is not None
            and pred_obj.response_text is not None
            and pred_obj.response_text.strip() != ""
        )

        if has_response:
            num_responded += 1
            clip_scores = [j.score for j in judges]
            scores_per_clip.append(clip_scores)

    score_how_val = compute_how_score(scores_per_clip)
    coverage_val = coverage(num_responded, total)
    r_gap_val = judge_disagreement_rate(scores_per_clip)

    return QualityResult(
        score_how=score_how_val,
        coverage=coverage_val,
        r_gap=r_gap_val,
        num_total=total,
        num_responded=num_responded,
    )
