"""Data model classes for SocialOmni benchmark.

Defines all dataclasses for video clips, samples, predictions, judge scores,
and the benchmark dataset container.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Literal

from socialomni.categories import Domain, Subcategory

VALID_CHOICES = frozenset({"A", "B", "C", "D"})
VALID_JUDGE_SCORES = frozenset({25, 50, 75, 100})


@dataclass
class VideoClip:
    """A single video clip in the benchmark dataset."""

    video_id: str
    domain: Domain
    subcategory: Subcategory
    duration: float
    is_consistent: bool
    transcript: str = ""
    speakers: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if isinstance(self.domain, str):
            self.domain = Domain(self.domain)
        if isinstance(self.subcategory, str):
            self.subcategory = Subcategory(self.subcategory)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a plain dictionary."""
        return {
            "video_id": self.video_id,
            "domain": self.domain.value,
            "subcategory": self.subcategory.value,
            "duration": self.duration,
            "is_consistent": self.is_consistent,
            "transcript": self.transcript,
            "speakers": list(self.speakers),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VideoClip:
        """Deserialize from a plain dictionary."""
        return cls(
            video_id=data["video_id"],
            domain=Domain(data["domain"]),
            subcategory=Subcategory(data["subcategory"]),
            duration=data["duration"],
            is_consistent=data["is_consistent"],
            transcript=data.get("transcript", ""),
            speakers=data.get("speakers", []),
        )


@dataclass
class PerceptionSample:
    """A sample for Task I: Who (speaker identification).

    The model must identify who is speaking at a given timestamp from 4 options.
    """

    clip: VideoClip
    timestamp: float
    options: list[str]
    ground_truth: Literal["A", "B", "C", "D"]
    is_consistent: bool
    sample_id: str = ""

    def __post_init__(self) -> None:
        if len(self.options) != 4:
            msg = f"Exactly 4 options required, got {len(self.options)}"
            raise ValueError(msg)
        if self.ground_truth not in VALID_CHOICES:
            msg = f"ground_truth must be A/B/C/D, got '{self.ground_truth}'"
            raise ValueError(msg)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a plain dictionary."""
        return {
            "sample_id": self.sample_id,
            "clip": self.clip.to_dict(),
            "timestamp": self.timestamp,
            "options": list(self.options),
            "ground_truth": self.ground_truth,
            "is_consistent": self.is_consistent,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PerceptionSample:
        """Deserialize from a plain dictionary."""
        return cls(
            clip=VideoClip.from_dict(data["clip"]),
            timestamp=data["timestamp"],
            options=data["options"],
            ground_truth=data["ground_truth"],
            is_consistent=data["is_consistent"],
            sample_id=data.get("sample_id", ""),
        )


@dataclass
class GenerationSample:
    """A sample for Task II: When & How (turn-taking and response quality).

    ground_truth_timestamp is tau* -- the true time the candidate should speak.
    """

    clip: VideoClip
    ground_truth_timestamp: float
    candidate_speaker: str
    reference_responses: list[str] = field(default_factory=list)
    sample_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a plain dictionary."""
        return {
            "sample_id": self.sample_id,
            "clip": self.clip.to_dict(),
            "ground_truth_timestamp": self.ground_truth_timestamp,
            "candidate_speaker": self.candidate_speaker,
            "reference_responses": list(self.reference_responses),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GenerationSample:
        """Deserialize from a plain dictionary."""
        return cls(
            clip=VideoClip.from_dict(data["clip"]),
            ground_truth_timestamp=data["ground_truth_timestamp"],
            candidate_speaker=data["candidate_speaker"],
            reference_responses=data.get("reference_responses", []),
            sample_id=data.get("sample_id", ""),
        )


@dataclass
class ModelPrediction:
    """A model's prediction for a single sample.

    For perception (Task I): `prediction` is the chosen option (A/B/C/D).
    For generation timing (Task II - When): `entry_time` is the predicted
        timestamp (tau_hat), or None if the model never says YES.
    For generation quality (Task II - How): `response_text` is the generated
        response.
    """

    model_name: str
    sample_id: str
    prediction: str | None = None
    entry_time: float | None = None
    response_text: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a plain dictionary."""
        return {
            "model_name": self.model_name,
            "sample_id": self.sample_id,
            "prediction": self.prediction,
            "entry_time": self.entry_time,
            "response_text": self.response_text,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelPrediction:
        """Deserialize from a plain dictionary."""
        return cls(
            model_name=data["model_name"],
            sample_id=data["sample_id"],
            prediction=data.get("prediction"),
            entry_time=data.get("entry_time"),
            response_text=data.get("response_text"),
        )


@dataclass
class JudgeScore:
    """A score from one of the 3 LLM judges for a response.

    score must be one of {25, 50, 75, 100}.
    """

    judge_name: str
    score: int

    def __post_init__(self) -> None:
        if self.score not in VALID_JUDGE_SCORES:
            msg = f"Score must be in {{25, 50, 75, 100}}, got {self.score}"
            raise ValueError(msg)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a plain dictionary."""
        return {
            "judge_name": self.judge_name,
            "score": self.score,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> JudgeScore:
        """Deserialize from a plain dictionary."""
        return cls(
            judge_name=data["judge_name"],
            score=data["score"],
        )


@dataclass
class BenchmarkDataset:
    """Container for the full SocialOmni benchmark dataset."""

    perception_samples: list[PerceptionSample] = field(default_factory=list)
    generation_samples: list[GenerationSample] = field(default_factory=list)

    @property
    def num_perception(self) -> int:
        """Number of perception (Task I) samples."""
        return len(self.perception_samples)

    @property
    def num_generation(self) -> int:
        """Number of generation (Task II) samples."""
        return len(self.generation_samples)

    @property
    def num_consistent(self) -> int:
        """Number of consistent perception samples."""
        return sum(1 for s in self.perception_samples if s.is_consistent)

    @property
    def num_inconsistent(self) -> int:
        """Number of inconsistent perception samples."""
        return sum(1 for s in self.perception_samples if not s.is_consistent)

    def filter_by_domain(self, domain: Domain) -> BenchmarkDataset:
        """Return a new dataset containing only samples from the given domain."""
        return BenchmarkDataset(
            perception_samples=[
                s for s in self.perception_samples
                if s.clip.domain == domain
            ],
            generation_samples=[
                s for s in self.generation_samples
                if s.clip.domain == domain
            ],
        )

    def filter_by_subcategory(self, subcategory: Subcategory) -> BenchmarkDataset:
        """Return a new dataset containing only samples from the given subcategory."""
        return BenchmarkDataset(
            perception_samples=[
                s for s in self.perception_samples
                if s.clip.subcategory == subcategory
            ],
            generation_samples=[
                s for s in self.generation_samples
                if s.clip.subcategory == subcategory
            ],
        )

    def filter_perception_by_consistency(
        self, is_consistent: bool
    ) -> list[PerceptionSample]:
        """Return perception samples filtered by consistency."""
        return [
            s for s in self.perception_samples
            if s.is_consistent == is_consistent
        ]

    def get_domains_present(self) -> set[Domain]:
        """Return the set of domains present in the dataset."""
        domains: set[Domain] = set()
        for s in self.perception_samples:
            domains.add(s.clip.domain)
        for s in self.generation_samples:
            domains.add(s.clip.domain)
        return domains

    def get_subcategories_present(self) -> set[Subcategory]:
        """Return the set of subcategories present in the dataset."""
        subcats: set[Subcategory] = set()
        for s in self.perception_samples:
            subcats.add(s.clip.subcategory)
        for s in self.generation_samples:
            subcats.add(s.clip.subcategory)
        return subcats

    def stats(self) -> dict[str, Any]:
        """Return summary statistics about the dataset."""
        domains = self.get_domains_present()
        subcats = self.get_subcategories_present()

        domain_counts: dict[str, dict[str, int]] = {}
        for domain in domains:
            filtered = self.filter_by_domain(domain)
            domain_counts[domain.value] = {
                "perception": filtered.num_perception,
                "generation": filtered.num_generation,
            }

        return {
            "num_perception": self.num_perception,
            "num_generation": self.num_generation,
            "num_consistent": self.num_consistent,
            "num_inconsistent": self.num_inconsistent,
            "num_domains": len(domains),
            "num_subcategories": len(subcats),
            "domain_counts": domain_counts,
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a plain dictionary."""
        return {
            "perception_samples": [s.to_dict() for s in self.perception_samples],
            "generation_samples": [s.to_dict() for s in self.generation_samples],
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialize to a JSON string."""
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BenchmarkDataset:
        """Deserialize from a plain dictionary."""
        return cls(
            perception_samples=[
                PerceptionSample.from_dict(s)
                for s in data.get("perception_samples", [])
            ],
            generation_samples=[
                GenerationSample.from_dict(s)
                for s in data.get("generation_samples", [])
            ],
        )

    @classmethod
    def from_json(cls, json_str: str) -> BenchmarkDataset:
        """Deserialize from a JSON string."""
        return cls.from_dict(json.loads(json_str))
