#!/usr/bin/env python3
"""End-to-end demo for SocialOmni benchmark evaluation.

Creates synthetic benchmark data, runs evaluation across all three dimensions
(Who, When, How), and prints a formatted report.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

# Allow running from the examples/ directory or project root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from socialomni.benchmark import SocialOmniBenchmark
from socialomni.categories import (
    ALL_SUBCATEGORIES,
    Domain,
    Subcategory,
    get_domain,
)
from socialomni.data_model import (
    BenchmarkDataset,
    GenerationSample,
    JudgeScore,
    ModelPrediction,
    PerceptionSample,
    VideoClip,
)


def build_synthetic_dataset(
    num_perception: int = 40,
    num_generation: int = 20,
    seed: int = 42,
) -> BenchmarkDataset:
    """Build a synthetic dataset for demonstration purposes."""
    rng = random.Random(seed)
    choices = ["A", "B", "C", "D"]

    perception_samples: list[PerceptionSample] = []
    generation_samples: list[GenerationSample] = []

    for i in range(num_perception):
        subcat = rng.choice(ALL_SUBCATEGORIES)
        domain = get_domain(subcat)
        is_consistent = rng.random() < 0.86  # ~86% consistent like the real dataset

        clip = VideoClip(
            video_id=f"perc_{i:04d}",
            domain=domain,
            subcategory=subcat,
            duration=rng.uniform(10.0, 60.0),
            is_consistent=is_consistent,
            transcript=f"Synthetic transcript for perception clip {i}.",
            speakers=["Speaker_A", "Speaker_B", "Speaker_C", "Speaker_D"],
        )
        perception_samples.append(
            PerceptionSample(
                clip=clip,
                timestamp=rng.uniform(1.0, clip.duration - 1.0),
                options=["Speaker_A", "Speaker_B", "Speaker_C", "Speaker_D"],
                ground_truth=rng.choice(choices),
                is_consistent=is_consistent,
                sample_id=f"perc_{i:04d}",
            )
        )

    for i in range(num_generation):
        subcat = rng.choice(ALL_SUBCATEGORIES)
        domain = get_domain(subcat)

        clip = VideoClip(
            video_id=f"gen_{i:04d}",
            domain=domain,
            subcategory=subcat,
            duration=rng.uniform(20.0, 120.0),
            is_consistent=True,
            transcript=f"Synthetic transcript for generation clip {i}.",
            speakers=["Speaker_A", "Speaker_B"],
        )
        gt_time = rng.uniform(5.0, clip.duration - 5.0)
        generation_samples.append(
            GenerationSample(
                clip=clip,
                ground_truth_timestamp=gt_time,
                candidate_speaker="Speaker_A",
                reference_responses=[
                    f"Reference response {j} for clip {i}."
                    for j in range(2)
                ],
                sample_id=f"gen_{i:04d}",
            )
        )

    return BenchmarkDataset(
        perception_samples=perception_samples,
        generation_samples=generation_samples,
    )


def simulate_model_predictions(
    dataset: BenchmarkDataset,
    model_name: str = "SimulatedOLM",
    seed: int = 123,
) -> tuple[
    dict[str, ModelPrediction],
    dict[str, ModelPrediction],
    dict[str, list[JudgeScore]],
]:
    """Simulate model predictions for all tasks."""
    rng = random.Random(seed)
    choices = ["A", "B", "C", "D"]
    score_options = [25, 50, 75, 100]

    # Task I: Perception predictions
    perception_preds: dict[str, ModelPrediction] = {}
    for sample in dataset.perception_samples:
        # Simulate ~60% accuracy
        if rng.random() < 0.6:
            pred = sample.ground_truth
        else:
            wrong_choices = [c for c in choices if c != sample.ground_truth]
            pred = rng.choice(wrong_choices)

        # Occasionally produce non-parsable output (~5%)
        if rng.random() < 0.05:
            pred = "INVALID"

        perception_preds[sample.sample_id] = ModelPrediction(
            model_name=model_name,
            sample_id=sample.sample_id,
            prediction=pred,
        )

    # Task II: Generation predictions
    generation_preds: dict[str, ModelPrediction] = {}
    judge_scores: dict[str, list[JudgeScore]] = {}

    for sample in dataset.generation_samples:
        # Simulate timing: add random offset
        if rng.random() < 0.1:
            entry_time = None  # No response
        else:
            offset = rng.gauss(0.5, 3.0)
            entry_time = sample.ground_truth_timestamp + offset

        # Simulate response text
        has_response = entry_time is not None and rng.random() < 0.9
        response_text = (
            f"Simulated response for {sample.sample_id}."
            if has_response
            else None
        )

        generation_preds[sample.sample_id] = ModelPrediction(
            model_name=model_name,
            sample_id=sample.sample_id,
            entry_time=entry_time,
            response_text=response_text,
        )

        # Simulate judge scores
        judge_scores[sample.sample_id] = [
            JudgeScore(f"judge_{j}", rng.choice(score_options))
            for j in range(3)
        ]

    return perception_preds, generation_preds, judge_scores


def main() -> None:
    """Run the demo."""
    print("SocialOmni Benchmark Demo")
    print("=" * 60)
    print()

    # 1. Build synthetic dataset
    print("1. Building synthetic dataset...")
    dataset = build_synthetic_dataset(num_perception=40, num_generation=20)
    print(f"   Dataset stats: {json.dumps(dataset.stats(), indent=2)}")
    print()

    # 2. Simulate model predictions
    print("2. Simulating model predictions...")
    perc_preds, gen_preds, judges = simulate_model_predictions(dataset)
    print(f"   Perception predictions: {len(perc_preds)}")
    print(f"   Generation predictions: {len(gen_preds)}")
    print(f"   Judge score entries:    {len(judges)}")
    print()

    # 3. Run benchmark evaluation
    print("3. Running benchmark evaluation...")
    benchmark = SocialOmniBenchmark(dataset)
    report = benchmark.evaluate(
        model_name="SimulatedOLM",
        perception_predictions=perc_preds,
        generation_predictions=gen_preds,
        judge_scores=judges,
    )
    print()

    # 4. Print formatted report
    print("4. Results:")
    print()
    formatted = benchmark.format_report(report)
    print(formatted)

    # 5. Print raw JSON report summary
    print()
    print("5. Raw perception overall metrics:")
    if "perception" in report:
        perc = report["perception"]["overall"]
        print(f"   {json.dumps(perc, indent=2)}")

    print()
    print("Demo complete.")


if __name__ == "__main__":
    main()
