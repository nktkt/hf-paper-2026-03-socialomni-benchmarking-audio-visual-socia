"""Individual metric functions for SocialOmni benchmark.

All functions are stateless and operate on basic Python types.
No external dependencies are used.
"""

from __future__ import annotations

from collections.abc import Sequence

VALID_CHOICES = ("A", "B", "C", "D")


def top1_accuracy(
    predictions: Sequence[str | None],
    ground_truths: Sequence[str],
) -> float:
    """Compute top-1 accuracy.

    Non-parsable predictions (not in {A, B, C, D} or None) count as incorrect.
    Returns 0.0 if there are no samples.
    """
    if len(predictions) == 0:
        return 0.0
    correct = 0
    for pred, gt in zip(predictions, ground_truths, strict=False):
        if pred is not None and pred == gt:
            correct += 1
    return correct / len(predictions)


def macro_f1(
    predictions: Sequence[str | None],
    ground_truths: Sequence[str],
    num_classes: int = 4,
) -> float:
    """Compute macro-averaged F1 over the label classes.

    Classes are A, B, C, D (the first num_classes of VALID_CHOICES).
    Classes with zero support contribute F1=0.0 to the macro average.
    Non-parsable predictions are treated as a wrong class.
    Returns 0.0 if there are no samples.
    """
    if len(predictions) == 0:
        return 0.0

    classes = VALID_CHOICES[:num_classes]
    f1_sum = 0.0

    for cls in classes:
        tp = 0
        fp = 0
        fn = 0
        for pred, gt in zip(predictions, ground_truths, strict=False):
            if pred == cls and gt == cls:
                tp += 1
            elif pred == cls and gt != cls:
                fp += 1
            elif pred != cls and gt == cls:
                fn += 1

        if tp == 0:
            f1_sum += 0.0
        else:
            precision = tp / (tp + fp)
            recall = tp / (tp + fn)
            f1 = 2 * precision * recall / (precision + recall)
            f1_sum += f1

    return f1_sum / num_classes


def consistency_gap(acc_cons: float, acc_incons: float) -> float:
    """Compute Delta_cons = Acc_consistent - Acc_inconsistent.

    A larger gap means the model relies more on audio-visual consistency.
    """
    return acc_cons - acc_incons


def timing_offset(
    predicted_time: float | None,
    ground_truth_time: float,
) -> float | None:
    """Compute timing offset Delta_tau = predicted - ground_truth.

    Returns None if predicted_time is None (model never responded YES).
    """
    if predicted_time is None:
        return None
    return predicted_time - ground_truth_time


def classify_timing(
    offset: float | None,
    thresholds: tuple[float, float, float] = (1.0, 2.0, 5.0),
) -> str:
    """Classify a timing offset into a category.

    Categories per the paper:
        - "INTERRUPTED": offset < -threshold[0]
        - "PERFECT": -threshold[0] <= offset <= threshold[1]
        - "DELAYED": threshold[1] < offset <= threshold[2]
        - "TOO_LATE": offset > threshold[2]
        - "NO_RESPONSE": offset is None (model never said YES)

    Args:
        offset: The timing offset (predicted - ground_truth), or None.
        thresholds: Tuple of (t1, t2, t3) thresholds in seconds.

    Returns:
        Category string.
    """
    if offset is None:
        return "NO_RESPONSE"

    t1, t2, t3 = thresholds

    if offset < -t1:
        return "INTERRUPTED"
    elif offset <= t2:
        return "PERFECT"
    elif offset <= t3:
        return "DELAYED"
    else:
        return "TOO_LATE"


def collapse_timing(category: str) -> str:
    """Collapse detailed timing category to E/O/L.

    - E (Early) = INTERRUPTED
    - O (On-time) = PERFECT
    - L (Late) = DELAYED, TOO_LATE, NO_RESPONSE
    """
    if category == "INTERRUPTED":
        return "E"
    elif category == "PERFECT":
        return "O"
    else:
        return "L"


def on_time_rate(timing_categories: Sequence[str]) -> float:
    """Compute the on-time rate: fraction of PERFECT predictions.

    This is the primary metric for the When dimension.
    Returns 0.0 if there are no samples.
    """
    if len(timing_categories) == 0:
        return 0.0
    perfect_count = sum(1 for c in timing_categories if c == "PERFECT")
    return perfect_count / len(timing_categories)


def compute_how_score(judge_scores_per_clip: Sequence[Sequence[int]]) -> float:
    """Compute Score_how: mean of per-clip average judge scores.

    Each inner sequence should contain exactly 3 judge scores from {25,50,75,100}.
    Returns 0.0 if there are no clips.

    Args:
        judge_scores_per_clip: A sequence of sequences, where each inner
            sequence contains the judge scores for one clip.
    """
    if len(judge_scores_per_clip) == 0:
        return 0.0

    clip_means: list[float] = []
    for scores in judge_scores_per_clip:
        if len(scores) == 0:
            continue
        clip_mean = sum(scores) / len(scores)
        clip_means.append(clip_mean)

    if len(clip_means) == 0:
        return 0.0
    return sum(clip_means) / len(clip_means)


def coverage(num_responded: int, total: int) -> float:
    """Compute coverage: fraction of clips that received a response.

    Returns 0.0 if total is 0.
    """
    if total == 0:
        return 0.0
    return num_responded / total


def judge_disagreement_rate(
    judge_scores_per_clip: Sequence[Sequence[int]],
    threshold: int = 25,
) -> float:
    """Compute R_gap: fraction of clips where judges disagree by >= threshold.

    For each clip, check if the max score - min score >= threshold.
    Returns 0.0 if there are no clips.
    """
    if len(judge_scores_per_clip) == 0:
        return 0.0

    disagreed = 0
    total = 0
    for scores in judge_scores_per_clip:
        if len(scores) < 2:
            continue
        total += 1
        score_range = max(scores) - min(scores)
        if score_range >= threshold:
            disagreed += 1

    if total == 0:
        return 0.0
    return disagreed / total
