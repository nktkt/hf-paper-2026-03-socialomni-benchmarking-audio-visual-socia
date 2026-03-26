# Assumptions and Limitations

## Assumptions

1. **Offline evaluation only.** The benchmark library evaluates pre-computed
   predictions against ground-truth labels. It does not run any model inference.

2. **Prediction format.** Perception predictions are single characters from
   {A, B, C, D}. Any other value is treated as incorrect (non-parsable).

3. **Timing stride.** The turn-taking evaluation assumes a stride of delta=1s
   as specified in the paper. Predictions provide the first YES timestamp
   directly.

4. **Timing thresholds.** Default thresholds are (1, 2, 5) seconds as defined
   in the paper:
   - Interrupted: offset < -1
   - Perfect: -1 <= offset <= 2
   - Delayed: 2 < offset <= 5
   - TooLate: offset > 5
   - NoResponse: model never responds YES (entry_time is None)

5. **Judge scores.** Each clip receives scores from exactly 3 judges, each
   scoring on the set {25, 50, 75, 100}. The per-clip score is the mean of
   the three judge scores.

6. **Consistency labels.** Each perception sample has an `is_consistent` flag
   indicating whether audio-visual cues are aligned (1725 consistent, 275
   inconsistent in the full dataset).

7. **Domain/subcategory mapping.** The 15 subcategories map to 4 domains as
   defined in the paper. Each clip belongs to exactly one subcategory.

8. **No external dependencies.** The library uses only the Python standard
   library (Python 3.10+). No numpy, torch, or other packages are required.

## Limitations

1. **No media processing.** The library cannot load, decode, or process video
   or audio files. It works only with structured metadata and predictions.

2. **No model integration.** There is no inference pipeline. Users must
   generate predictions externally and feed them into the evaluation API.

3. **Synthetic testing only.** All tests use synthetic data. Validation against
   real SocialOmni benchmark data requires the actual dataset.

4. **No statistical significance tests.** The MVP computes point estimates for
   all metrics but does not include confidence intervals or significance tests.

5. **Single-threaded evaluation.** The evaluation pipeline is sequential and
   does not parallelize across samples or metrics.

6. **English-only documentation.** All documentation and code comments are in
   English.

7. **Macro-F1 implementation.** The macro-F1 uses a standard per-class
   precision/recall/F1 approach averaged across 4 classes (A, B, C, D). Classes
   with zero support contribute an F1 of 0.0 to the macro average.
