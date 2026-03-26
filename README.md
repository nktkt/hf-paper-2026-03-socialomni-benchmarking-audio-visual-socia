# SocialOmni

Benchmarking Audio-Visual Social Interactivity in Omni-Modal LLMs.

## Overview

SocialOmni is a benchmark for evaluating how well omni-modal large language
models (OLMs) understand and participate in social interactions through
audio-visual cues. It measures three dimensions:

- **Task I: Who (Perception)** -- Speaker identification from audio-visual
  signals. Given a video clip, audio, timestamp, and 4 candidate speakers,
  the model must identify who is speaking.

- **Task II: When (Generation - Timing)** -- Turn-taking timing prediction.
  Given a video prefix and a candidate speaker, the model must predict when
  that speaker should begin talking.

- **Task II: How (Generation - Quality)** -- Response quality evaluation.
  Three LLM judges score the model's generated responses on a
  {25, 50, 75, 100} scale.

The benchmark covers 2209 video clips across 4 domains (Entertainment,
Professional, Daily Life, Narrative) and 15 subcategories.

## Installation

```bash
pip install -e ".[dev]"
```

Or without installation, run directly from the source:

```bash
PYTHONPATH=src python examples/demo.py
```

## Project Structure

```
src/socialomni/
  __init__.py          Package init with version string
  categories.py        Domain/subcategory taxonomy (4 domains, 15 subcategories)
  data_model.py        Dataclasses for clips, samples, predictions, scores
  metrics.py           Individual metric functions (accuracy, F1, timing, etc.)
  evaluation.py        Algorithm 1 (perception) and Algorithm 2 (generation)
  benchmark.py         Orchestration class for full benchmark evaluation

tests/
  test_metrics.py      Unit tests for metric functions
  test_evaluation.py   Tests for evaluation pipelines
  test_data_model.py   Tests for data model classes
  test_benchmark.py    Integration tests for full pipeline

examples/
  demo.py              End-to-end demo with synthetic data
  sample_data.json     Example data entries

docs/
  plan.md              MVP plan and architecture
  assumptions.md       Assumptions and limitations
  review.md            Quality review checklist
```

## Usage

### Quick Start

```python
from socialomni.benchmark import SocialOmniBenchmark
from socialomni.data_model import BenchmarkDataset

# Load dataset from JSON
benchmark = SocialOmniBenchmark.from_json_file("path/to/dataset.json")

# Run evaluation
report = benchmark.evaluate(
    model_name="YourModel",
    perception_predictions=perception_preds,
    generation_predictions=generation_preds,
    judge_scores=judge_scores,
)

# Print formatted report
print(benchmark.format_report(report))
```

### Metrics

**Perception (Task I):**
- Top-1 accuracy (overall, consistent, inconsistent)
- Consistency gap (Delta_cons = Acc_consistent - Acc_inconsistent)
- Macro-F1 across 4 answer classes

**Timing (Task II - When):**
- Timing categories: Interrupted, Perfect, Delayed, TooLate, NoResponse
- Collapsed categories: Early (E), On-time (O), Late (L)
- On-time rate (primary metric)
- Mean timing offset

**Quality (Task II - How):**
- Score_how: mean of per-clip 3-judge averages
- Coverage: fraction of clips with responses
- R_gap: fraction of clips with judge disagreement >= 25 points

## Running Tests

```bash
pytest
```

With verbose output:

```bash
pytest -v
```

## Linting

```bash
ruff check src/ tests/
```

## Models Evaluated

The paper evaluates 12 omni-modal LLMs:
GPT-4o, Gemini 2.5 Pro, Gemini 2.5 Flash, Gemini 3 Flash Preview,
Gemini 3 Pro Preview, Qwen3-Omni, Qwen3-Omni-Thinking, Qwen2.5-Omni,
OmniVinci, VITA-1.5, Baichuan-Omni-1.5, MiniOmni2.

## Data

The full SocialOmni benchmark contains:
- 2209 video clips total
- 2000 perception samples (1725 consistent + 275 inconsistent)
- 209 generation samples
- 15 subcategories across 4 domains

| Domain | Subcategories |
|--------|---------------|
| Entertainment | Entertainment, Sports, Art, Fashion |
| Professional | Business, Technology, Education, General |
| Daily Life | Daily, Food, Travel, Health |
| Narrative | Emotion, Real, Others |

## License

MIT
