# Model integration foundation — Step 32.37.2

StudentComplaintAI | 6500CSQR | Local research prototype

## Scope

This package adds the offline model registry, lazy inference adapters, development-only artifact preparation and synthetic contract/smoke verification. It deliberately does **not** edit the Flask routes, existing theme, database schema, application database, training/evaluation scripts or frozen research results. Database persistence and the student/staff workflow are subsequent steps.

| Task | Candidate | Runtime | Recommendation policy |
|---|---|---|---|
| Category | Weighted DistilBERT | CPU dynamic INT8, oneDNN, 4 threads, 128 tokens, no padding, one input | 1 label, no validated confidence threshold |
| Severity | Weighted TF-IDF logistic regression | CPU, existing 214-record training split, no fixed transformer token limit | 1 label; flag score below 0.40 |
| Routing | Weighted DistilBERT | CUDA FP16 autocast, FP32 saved weights, fixed 128-token padding, single input | 3 ranked labels; flag top score below 0.20 |

Every recommendation needs authorised staff confirmation, including those above a threshold. Model-estimated scores are uncalibrated. A low-score flag does not imply all above-threshold outputs are correct. No automatic emergency decisions, downgrade, assignment or routing occurs.

## Local artifact preparation

From the repository root with the existing virtual environment active:

    python -m application.PrepareModels

Run once. It verifies Git exclusion, frozen research code/evidence, package versions, source data hashes and the two transformer checkpoints. It restores the original development splits using the existing evaluation utilities. It fits the frozen severity pipeline only on the 214 training descriptions and labels; it compares every frozen metric at thresholds 0 and 0.40 on the unchanged 54-record validation split, saves a trusted local joblib pipeline and verifies serialisation parity.

The category adapter compares the six recorded aggregate validation classification metrics (correct predictions, accuracy, macro precision, macro recall, macro F1 and Administrative recall) for the selected weighted INT8 condition and checks the recorded count of 38 quantised linear layers. Weighted F1 is computed and reported as a new development-only descriptive metric; it was not recorded in the matched benchmark and is not claimed to have been reproduced. The first preparation attempt stopped at a missing WeightedF1 benchmark key before publication; the correction uses the explicit six-field reference schema, without changing the candidate, data, metrics, thresholds or held-out results. The routing adapter first reproduces the frozen validation reference with the original label-free FP16 Trainer procedure, then checks the actual single-complaint serving procedure against that reference. The serving change from batch 8 to batch 1 is accepted only if the aggregate metrics and confusion matrix, per-record top-three order and threshold flags match, token truncation count matches the frozen reference, and the maximum absolute difference across the class-score vectors is <= 0.005. This is a conservative numerical parity criterion introduced for integration, not a new threshold-selection or generalisation experiment.

On success, local artifacts are under the ignored models directory:

- models/application/SeverityPipeline.joblib
- models/application/ModelRegistry.json

The local registry records fingerprints for all files in each checkpoint, software versions, vocabulary and serving policy. Both original transformer weight hashes are pinned; the full routing inventory also matches the previously frozen hashes. Category ancillary files were not individually frozen in the original category evaluation; this step records their local hashes after reproducing its aggregate validation reference. Each task verifies its local files before lazy model loading; a loaded model is cached per process, so restart the service after approved artifact changes. Never load a downloaded or uploaded joblib file. A digest is an integrity check against the trusted local registry, not protection against an attacker who can replace both the file and registry.

A failed preparation does not publish a successful report. Most failures occur before the registry is published. An interruption during final output publication can leave a local registry without a complete report; preserve both paths and investigate rather than deleting or rerunning automatically.

Aggregate preparation evidence is written to results/modelIntegrationFoundation/ModelPreparation.json. No complaint descriptions, per-record scores, student identities or research data are exported. The independent test split is not read or scored. No new transformer training or threshold tuning is done. Preparation does not open the application database.

## Verification

After successful preparation:

    python -m application.VerifyInference

The 16 dependency-free unit tests cover label selection, confidence boundaries, ties, failure isolation, invalid score vectors, truncation, invalid input, model caching, missing manifest and artifact integrity. The model-backed smoke test uses only two invented descriptions (one short, one long) for six invocations. It verifies output shape, label membership, bounded scores, rank ordering, flag decisions, staff-confirmation requirement and truncation. It does not measure accuracy.

The aggregate verification report is written to results/modelIntegrationFoundation/InferenceVerification.json. Use --unit-only to run the contract suite without local artifacts or ML dependencies. No application database access occurs.

The service returns successful, unavailable and failed outcomes independently per task. Failure returns no suggestions and sets a review flag. A dedicated service instance should be created per application process; access is serialised within that instance. First-call latency includes loading/verification; subsequent calls use the process cache. Exception text and complaint text are not exposed as part of the inference result. Severity truncation is null (not applicable). The next workflow step must persist the submitted complaint before invoking these adapters, independently store task results and model version metadata, and always queue complaints for staff review.

## Privacy

Run git status and git ls-files -- models data/processed data/application after verification. Only new source files, this document and aggregate reports should be committed. Model files, the joblib pipeline (which may contain vocabulary derived from research data), local registry and research/application data must not be added to Git.

## Limitations and internal references

Development validation has previously been used for model selection. Reproduction is not a fresh held-out evaluation, operational validation, proof of safety, staff workload reduction or authorisation to collect live student complaints. The three evaluated vocabularies remain unchanged; unsupported categories and departments require staff involvement. The existing HTTP security and database tests do not yet cover AI persistence or end-to-end workflows.

- docs/ApplicationArchitectureDraft.md
- results/benchmarkFinal/FinalBenchmarkSummary.json
- results/severitySelection/SeveritySelection.json
- results/routingSelection/RoutingSelection.json
- evaluation/EvaluateSeverityBaselines.py
- evaluation/EvaluateSeverityConfidence.py
- evaluation/EvaluateFinalRouting.py
