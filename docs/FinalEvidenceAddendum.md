# StudentComplaintAI — Final technical evidence addendum

**Evidence snapshot:** 19 December 2026. This is an aggregate technical record and dissertation preparation aid, not the dissertation itself. Existing individual experiment reports and the earlier technical overview are retained. No model was trained, held-out record opened or research dataset copied to prepare this addendum.

## 1. Requirements and achieved scope

| Requirement | Evidence and implemented scope |
|---|---|
| Automated complaint classification | BERT, DistilBERT and ALBERT trained and compared on the original five-label problem. The frozen weighted INT8 DistilBERT candidate is integrated locally. |
| Efficiency comparison | Matched classification and inference benchmark; model size, parameters, latency, class weighting, layer freezing, LoRA, sequence length, FP16 autocast and INT8 experiments are recorded. |
| Prioritisation | Four-level severity suggestion using weighted TF-IDF logistic regression; low-confidence cases flagged, and every decision confirmed by staff. |
| Department routing | Weighted DistilBERT suggests up to three departments; responsible department and staff chosen by authorised staff, not autonomously assigned. |
| Interfaces and persistence | Student submission and tracking, staff review/assignment, complaint status lifecycle, administrative account management, role checks, SQLite persistence and immutable decision audit. |
| API | Same-origin authenticated student complaint JSON API with CSRF, owner checks and preserved HTML form fallback. |
| Recurring complaints | Staff/admin read-only aggregate category and department recurrence views, not semantic duplicate detection. |
| Requested eight detailed categories | Optional staff-only confirmation and separate current category counts, using versioned audit fields. This is a provisional functional extension, not eight-category AI training or verified supervisor approval of revised research scope. |

## 2. Data and leakage-control protocol

The primary experiment used the original University Students' Complaints dataset from Hugging Face. The recorded development pool contained 273 records before removing five repeated texts. The 268 remaining development records were split into 214 training and 54 fixed validation records; 59 held-out test records were retained separately. The recorded split uses seed 42 and a five-fold group-splitting procedure (selected fold 3, approximately 20.15% validation). Recorded training/validation/test comparisons all show zero group and text overlaps under the implemented checks. This is evidence of that specific grouping protocol, not proof that every semantic paraphrase is eliminated. The original five labels are Academic, Administrative, Finance, Infrastructure and Technical.

The held-out dataset is from the same source, not external validation. It was evaluated only under the earlier documented frozen protocols; do not reuse it for further candidate selection, threshold tuning or eight-category reannotation.

Source: [Split configuration](../results/SplitConfiguration.json), [held-out category evaluation](../results/independentTest/IndependentTestSummary.json).

## 3. Matched original five-category model comparison

All predictive metrics below use the fixed **54-record development validation** set, not the held-out test. Precision, recall and F1 are macro averages over the original five labels. State-dictionary sizes are decimal MB (excluding tokenizer/configuration); median and p95 latency are measured CPU pipeline milliseconds with batch size one, dynamic padding, maximum 128 tokens, and 162 timed observations per condition. The pipeline includes tokenisation, forward pass and output extraction, not first-use model loading, network latency, or the full web application.

| Condition | Accuracy % | Macro precision % | Macro recall % | Macro F1 % | Original parameters | State dict MB | Median ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BERT FP32 | 77.78 | 63.70 | 61.92 | 60.72 | 109,486,085 | 438.01 | 17.19 | 22.96 |
| DistilBERT FP32 | 85.19 | 68.91 | 71.52 | 68.92 | 66,957,317 | 267.86 | 9.01 | 11.82 |
| ALBERT FP32 | 83.33 | 69.07 | 67.78 | 65.83 | 11,687,429 | 46.76 | 15.89 | 22.63 |
| DistilBERT INT8 | 88.89 | 71.35 | 76.67 | 73.25 | 66,957,317 | 138.71 | 6.39 | 7.96 |
| Class-weighted DistilBERT FP32 | 87.04 | 71.54 | 76.36 | 73.14 | 66,957,317 | 267.86 | 8.72 | 11.64 |
| Class-weighted DistilBERT INT8 (selected) | 88.89 | 72.02 | 78.18 | 74.27 | 66,957,317 | 138.71 | 6.42 | 7.63 |

The selected candidate quantises 38 linear layers. Its state-dictionary size decreases approximately 48.22% compared with the matched weighted FP32 condition, and its median CPU pipeline latency decreases approximately 26.39%. INT8 changes numerical representation, not the original architectural parameter count. ALBERT has the smallest storage and parameter footprint but is slower in this specific CPU benchmark than standard DistilBERT, illustrating why parameter counts and inference latency must be measured separately.

Sources: [baseline comparison](../results/comparison/BaselineComparison.json), [final matched benchmark](../results/benchmarkFinal/FinalBenchmarkSummary.json).

## 4. Optimisation and robustness

| Study | Evidence | Interpretation |
|---|---|---|
| Layer freezing | Trainable parameters decrease from 66,957,317 to 21,858,053 (67.36% reduction). Mean three-fold macro F1 decreases from 0.6105 to 0.5386. | Fewer trainable parameters do not inherently reduce deployment weight size or improve accuracy. |
| LoRA | 741,893 trainable parameters (98.89% reduction relative to full training); adapter weights about 2.97 MB. Mean three-fold macro F1 decreases from 0.6105 to 0.5674. | Small adapter files exclude the base model; total parameters increase to 67,699,210 in the unmerged LoRA configuration. |
| Sequence length | On the 54 validation records, all token limits tested (32, 64, 96, 128) produced identical class predictions within each FP32/INT8 condition; 32 tokens truncated seven validation records. | Apparent stability on short validation messages does not prove it is safe to shorten every future complaint. Retain the verified 128-token runtime and flag truncation. |
| Seed stability | 18 runs across three seeds (42, 123, 2026), three grouped folds and two approaches. Mean pooled CPU INT8 macro F1 across seeds: standard 0.5893; class-weighted 0.6412 (SD 0.0314 for weighted). Weighted INT8 mean accuracy 75.37%, mean Administrative recall 4.17%. | Grouped validation gives less optimistic evidence than the fixed split. Minority-class failure is material even with weighting. |
| Quantisation | Compared FP32 and INT8 in a matched CPU benchmark, also measured fixed padding control and GPU FP32/FP16 autocast. | Use matched device, padding and timing boundaries; do not describe runtime autocast as reducing stored weight size. |

Sources: [layer freezing](../results/optimisation/layerFreezing/distilbertSeed42/LayerFreezingSummary.json), [LoRA](../results/optimisation/lora/distilbertSeed42/LoraSummary.json), [sequence length](../results/optimisation/sequenceLength/distilbertSeed42/SequenceLengthSummary.json), [seed stability](../results/optimisation/seedStability/distilbert/SeedStabilitySummary.json), [final benchmark](../results/benchmarkFinal/FinalBenchmarkSummary.json).

## 5. Frozen held-out evaluation

These are observed scores on 59 original same-source held-out records, not a new benchmark or external test. The deployment candidate was selected using development evidence before this evaluation.

| Condition | Correct / 59 | Accuracy % | Macro precision % | Macro recall % | Macro F1 % |
|---|---:|---:|---:|---:|---:|
| BERT FP32 | 53 | 89.83 | 72.51 | 73.60 | 72.87 |
| DistilBERT FP32 | 56 | 94.92 | 78.13 | 80.00 | 79.02 |
| ALBERT FP32 | 54 | 91.53 | 75.90 | 74.29 | 74.51 |
| DistilBERT INT8 | 54 | 91.53 | 74.64 | 76.45 | 75.50 |
| Weighted DistilBERT FP32 | 54 | 91.53 | 74.03 | 76.45 | 75.20 |
| Weighted DistilBERT INT8 (preselected) | 53 | 89.83 | 72.51 | 73.60 | 72.87 |

All six conditions had zero observed Administrative recall. Report this explicitly. Do not switch candidates retrospectively on held-out scores; the primary candidate's worse held-out accuracy than standard FP32 DistilBERT is part of the trade-off.

Source: [held-out five-category evaluation](../results/independentTest/IndependentTestSummary.json).

## 6. Severity and department routing

The severity model is weighted TF-IDF logistic regression, selected independently of category-model architecture. Without thresholding it correctly classified 43/59 held-out levels (72.88%, macro F1 0.5755). At its preselected 0.40 threshold, 24/59 records met the threshold; 23/24 were correctly classified and 35 were deferred. Four baseline underprioritisation errors were in the deferred set, but six of eleven urgent cases were also deferred. Retained accuracy of 95.83% is conditional on the retained subset, **not** accuracy over all 59 or proof of safety. Scores are not calibrated probabilities. All cases are subject to staff review.

The routing model correctly predicted the first department for 47/59 (79.66%) and included the correct department in its top three for 48/59 (81.36%). Eight actual department records belonged to a label outside the training vocabulary. The original evaluation attempt stopped on this label mismatch before held-out inference; the preserved recovery amendment scored every record and treated unseen actual labels as necessarily incorrect, without relabelling or training. At its frozen 0.20 threshold, 47 records were retained (44 correct) and 12 deferred; all eight unseen actual records were deferred. This observation is not a guarantee of unknown-department detection. All department recommendations still require staff confirmation, whether flagged or not.

Sources: [frozen severity evaluation](../results/severityIndependent/SeverityIndependentSummary.json), [routing evaluation recovery](../results/routingIndependentRecovery/RoutingIndependentSummary.json).

## 7. Eight-category extension and data suitability

The primary text-only review saved 268 decisions, 258 candidate labels and 10 uncertain decisions. The supplementary Kaggle archive contained 1,005 rows, 999 nonempty normalised unique texts and 11 original publisher genres. These genres and the demographic attributes were not used as eight-category ground truth or model inputs. A targeted manual review saved 47 decisions with 40 qualified candidate labels and seven unresolved/excluded decisions. These are provisional human-assisted decisions, not independently verified gold labels.

| Requested category | Primary qualified rows | Secondary qualified rows | Combined heuristic groups |
|---|---:|---:|---:|
| Academic | 21 | 26 | 34 |
| Assessment | 8 | 0 | 2 |
| Registration | 0 | 0 | 0 |
| Fees | 23 | 0 | 17 |
| Facilities | 113 | 1 | 76 |
| IT | 63 | 4 | 34 |
| Library | 4 | 7 | 8 |
| Student Services | 26 | 2 | 11 |

Only six categories meet the preliminary minimum of five heuristic groups. That minimum is a screening check, not a formal sample-size adequacy criterion. Combined heuristic groups use a different cross-source grouping method from the original primary-only group counts; do not add the original group counts directly to the new ones. The combined report records no conflicting group labels under its heuristic, but privacy review and labelling are not independently verified. Data-use permissions for the secondary source were self-reported by the researcher; documentary evidence was not present and independent verification remains absent. The original held-out set was not accessed by either review.

The other supervisor-suggested sources were investigated at dataset-card level: [An-Najah University chatbot intent data](https://huggingface.co/datasets/NajahUniv/arabic-univeristy-chatbot-qa) describes synthetic multilingual intent questions, and [Indonesian Campus Complaints](https://huggingface.co/datasets/YogaSWD/indonesian-campus-complaints) discloses synthetic/template-generated Indonesian examples. Neither was integrated or used as real-world eight-category validation. They must not be presented as genuine independently labelled English complaints.

The eight-category staff option preserves the five-category model and its trained label space. Staff can record an independent detailed label or leave it unconfirmed. No result is claimed for eight-category predictive performance. The eventual research-scope decision should be explicitly recorded.

Sources: [primary readiness](../results/eightCategoryReview/EightCategoryReadiness.json), [secondary audit](../results/secondaryDatasetAudit/SecondaryDatasetAudit.json), [combined targeted review](../results/secondaryDatasetAudit/SecondaryTargetReview.json), [staff detail design](DetailedCategoryFoundation.md).

## 8. Software verification and limitations

| Milestone | Evidence (do not add overlapping suite runs) |
|---|---|
| Earlier integrated system | 228 automated checks passed; separate synthetic real-model journeys completed under earlier system verification. |
| Complaint API extension | 23 new API tests; recorded cumulative 251 checks passed. Two invented real-model API cases generated six successful task invocations and ten suggestions. |
| Recurring analytics | 25 new analytics tests; recorded cumulative 276 checks passed. |
| Optional detailed category | Packaging run: 70 successful checks across detailed-category service and existing database/inference/workflow suites; three HTTP tests skipped in that environment due to unavailable Flask and Werkzeug. User's terminal result on 19 December confirms 120/120 targeted existing HTTP/regression checks passed. The separate 14-test detailed-category suite and subsequent complete local suite should be documented from the actual terminal results before claiming a new cumulative total. A screenshot shows the detailed-category assignment field rendered, not an independent proof of all workflow operations. |

The application is a local demonstration, not an institutional deployment. The core permission model is prototype-wide for staff/admin queue reading, and lifecycle changes are subject to assigned-staff/admin rules. There is no claim of end-user usability, production load testing, clinical or safety triage suitability, calibrated confidence, or comprehensive security/accessibility certification. Preserve the application database, original data, review files, secrets, frozen model artifacts, and research participant content only in authorised private storage. Do not include private data or model weights in source-control evidence.

Sources: [final system verification](../results/finalSystem/FinalSystemVerification.json), [API verification](../results/complaintApi/ComplaintApiVerification.json), [recurrence verification](../results/recurringAnalytics/RecurringAnalyticsVerification.json), [detailed staff category verification instructions](DetailedCategoryFoundation.md).

## 9. Dissertation preparation

The supplied dissertation template is a structure and formatting constraint, not a completed report. The dissertation should derive its claims from the original brief and assessment rubric, supervisor guidance, actual ethics documentation, meeting records, and the repository evidence above. The introduction and research objectives must distinguish the implemented and evaluated five-class classifier from the requested detailed taxonomy; the research methodology must document grouping, preprocessing, model selection and held-out handling; the results chapter should explain both favourable efficiency comparisons and negative results. Use original test evidence and fictional demonstration screenshots, never raw research complaints. Include diagrams of the actual application architecture and data model, experimental charts with measured values and denominators, critical limitations, future improvements, and appendices as required by the real template. This addendum is not a substitute for the full research report or a guarantee that every brief criterion is satisfied.

The earlier final installation guide remains applicable (existing virtual environment and private model files); newer extension documents specify their incremental changes. No original file is replaced by this addendum.

## 10. Final application regression verification
19 December 2026: All 288 application tests passed in 108.217 seconds, including detailed-category verification. This result concerns software functionality, not predictive model accuracy.
