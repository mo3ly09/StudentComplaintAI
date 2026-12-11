# Held-out Five-Category Classification Evaluation Protocol

**Project:** StudentComplaintAI — Mohammed Aly (6500CSQR)  
**Status:** Protocol fixed before held-out classifier scoring; research candidate, not deployment approval.  
**Basis:** Steps 19–27, existing authorised Al Amin dataset, and the matched deployment benchmark.

## Objective and selection

Estimate held-out classification performance for the existing five-category task. The primary research candidate is the saved class-weighted DistilBERT seed-42 classifier with CPU dynamic INT8 quantisation, selected from development evidence (Step 25 multi-seed mean pooled macro F1: 0.6412; Step 26 validation macro F1: 0.742742610457689). This is not a new training run, a search for a better seed, or a decision to deploy autonomously. Supervisor review of final deployment remains required under the experimental plan.

The fixed comparators are BERT FP32, ALBERT FP32, standard DistilBERT FP32 and INT8, and class-weighted DistilBERT FP32. All six conditions will be reported, regardless of results. The primary candidate will not be replaced on the basis of these test scores.

## Dataset and integrity

Use the existing processed split: 214 training, 54 validation and 59 held-out test records. Five categories are Academic, Administrative, Finance, Infrastructure and Technical, in that order. The previously recorded split checksums and model weights are verified before evaluation. The held-out set has already undergone privacy screening, preprocessing and aggregate audit; it is held out from training and model selection, not a wholly unseen or external dataset. Existing group and exact-text separation checks remain applicable to the verified files. The test data are not used for any further tuning of this classifier. If additional datasets, categories or revised models are introduced later, a fresh untouched evaluation set is needed for an unbiased evaluation of the revised system.

## Fixed execution and metrics

- Original saved checkpoints from Step 26; no retraining, checkpoint substitution or label modifications.
- CPU, four intra-op threads, oneDNN dynamic INT8 for both DistilBERT variants (38 linear layers); other conditions FP32.
- Batch size one, maximum 128 tokens, truncation enabled, no fixed padding. Tokenizer loaded locally from each checkpoint.
- Reproduce Step 26 validation accuracy and macro F1 before opening the held-out test file for scoring. Abort on mismatch and investigate without inspecting test predictions.
- Primary outcome: macro F1 over all five fixed labels, including zero scores where appropriate. Secondary outcomes: accuracy, macro precision and recall, weighted F1, category precision/recall/F1/support, confusion matrix, truncation counts and matched validation-to-test metric changes. Report Administrative recall explicitly.
- Aggregate results only. No complaint text, row-level prediction files or model weights exported to GitHub. The protocol and script must be committed before test scoring; an existing results directory blocks accidental reruns. Document any technical failure before retrying. No post-test hyperparameter or threshold tuning on these records.

## Interpretation and limitations

The test sample is small and comes from the same source, with related complaints organised in groups. Scores are descriptive and not evidence of external validity. A high aggregate score does not establish safe routing, especially for underrepresented Administrative complaints. The application will require human oversight; safety, severity prediction and routing are separate evaluation tasks. No additional datasets are authorised through this protocol. The LoRA metadata correction remains separate from this experiment.

## References

- Internal: `docs/ExperimentalPlan.md`, `results/SplitConfiguration.json`, `results/benchmarkFinal/FinalBenchmarkSummary.json`, `results/optimisation/seedStability/distilbert/`.
- PyTorch, dynamic quantisation: https://docs.pytorch.org/docs/main/generated/torch.ao.quantization.quantize_dynamic.html
- Scikit-learn, classification report: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html
