# SocialOmni Benchmark MVP Plan

## Summary

SocialOmni is a benchmark for evaluating audio-visual social interactivity in
omni-modal large language models (OLMs). It measures three dimensions of social
understanding:

1. **Who (Perception)** -- Speaker identification from audio-visual cues.
2. **When (Generation -- Timing)** -- Turn-taking timing prediction.
3. **How (Generation -- Quality)** -- Response quality via LLM judges.

The benchmark covers 2209 video clips across 4 domains and 15 subcategories.

## MVP Scope

- Data model classes for clips, samples, predictions, and judge scores.
- Category taxonomy (4 domains, 15 subcategories).
- Metric functions implementing the paper's formulas exactly.
- Evaluation pipelines for Algorithm 1 (perception) and Algorithm 2 (generation).
- Orchestration class that runs all three evaluation dimensions and produces
  summary reports with per-domain and per-subcategory breakdowns.
- Comprehensive tests (pytest) covering metrics, evaluation, data model, and
  integration.
- Demo script with synthetic data.
- No external dependencies beyond the Python standard library.

## Architecture

```
src/socialomni/
  __init__.py          # Version string
  categories.py        # Domain/subcategory taxonomy
  data_model.py        # Dataclasses for all benchmark entities
  metrics.py           # Individual metric functions
  evaluation.py        # Algorithm 1 + Algorithm 2 implementations
  benchmark.py         # Orchestration class

tests/
  test_metrics.py      # Unit tests for metric functions
  test_evaluation.py   # Tests for evaluation pipelines
  test_data_model.py   # Tests for data model
  test_benchmark.py    # Integration tests

examples/
  demo.py              # End-to-end demo with synthetic data
  sample_data.json     # Example data entries
```

## File Plan

| File | Purpose |
|------|---------|
| `src/socialomni/__init__.py` | Package init, version |
| `src/socialomni/categories.py` | Enum-like constants for domains/subcategories |
| `src/socialomni/data_model.py` | All dataclasses |
| `src/socialomni/metrics.py` | Stateless metric computations |
| `src/socialomni/evaluation.py` | Algorithm 1 and 2 |
| `src/socialomni/benchmark.py` | High-level orchestration |
| `tests/test_*.py` | Pytest test suites |
| `examples/demo.py` | Runnable demo |
| `examples/sample_data.json` | Example JSON data |
| `docs/plan.md` | This file |
| `docs/assumptions.md` | Assumptions and limitations |
| `docs/review.md` | Post-test quality review |

## Test Plan

- **test_metrics.py**: 15+ tests covering every metric function with known
  input/output pairs, edge cases (empty inputs, perfect scores, worst scores).
- **test_evaluation.py**: 10+ tests for perception and generation evaluation
  with synthetic samples, including edge cases like non-parsable predictions.
- **test_data_model.py**: 8+ tests for dataclass construction, serialization,
  filtering, and validation.
- **test_benchmark.py**: 3+ integration tests running the full pipeline
  end-to-end with synthetic datasets.

## Risks

- Metric definitions inferred from the paper may have ambiguities in edge cases
  (e.g., division by zero when no samples exist for a category).
- Without real video/audio data, the MVP only validates the scoring logic, not
  the full model inference pipeline.
- Judge score simulation in tests may not capture real-world disagreement
  patterns.

## Non-Goals

- Video/audio processing or feature extraction.
- Model inference or API calls to any LLM.
- Web UI or visualization dashboard.
- Data collection or annotation tooling.
- GPU/accelerator support.
