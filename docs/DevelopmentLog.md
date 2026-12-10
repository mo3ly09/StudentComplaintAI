# StudentComplaintAI - Project Development Log

## Project Information

Student: Mohammed Aly
Student ID: 101825
Module: 6500CSQR - Final Year Project
Supervisor: Dr. Hafeez Ur Rehman
Academic Year: 2026-2027

Project Title: An AI-Based System for Automated
Classification and Prioritisation of Student Complaints

---

## 25 November 2026

### Supervisor Meeting

Discussed university complaint datasets, transformer-based
classification, machine learning development, web application
integration and GitHub documentation.

Agreed actions:

- Review the approved project specification.
- Research appropriate university complaint datasets.
- Present shortlisted datasets for supervisor approval.
- Maintain regular development records through GitHub.

---

## Dataset Selection and Supervisor Feedback

The supervisor recommended the University Students
Complaints dataset from Hugging Face as the primary
source for the initial machine learning experiments.

Other shortlisted datasets were retained for potential
future experimentation and validation.

The supervisor recommended comparing three pretrained
transformer architectures:

- BERT
- DistilBERT
- ALBERT

The research will investigate classification performance,
parameter efficiency, model optimisation, compression
and computational requirements.

Required evaluation metrics:

- Accuracy
- Precision
- Recall
- F1-score
- Model parameter count
- Model size
- Inference time

---

## 8 December 2026

### Development Environment Setup

- Created the private StudentComplaintAI repository.
- Installed Git for Windows.
- Cloned the repository to the local development machine.
- Installed Python 3.11.9.
- Created an isolated Python virtual environment.
- Identified the NVIDIA RTX 5060 Laptop GPU.
- Identified approximately 8 GB of GPU memory.
- Identified 31.4 GB of system RAM.
- Installed PyTorch and supporting machine learning libraries.
- Verified successful library imports.
- Confirmed that no broken dependencies were detected.

### Project Documentation

- Established the project directory structure.
- Created the main project README.
- Recorded installed Python package versions.
- Configured Git exclusion rules to protect confidential data.
- Documented the approved primary dataset.
- Prepared the comparative experimental methodology.

### Development Evidence

- Project foundation commit: fe4a7da
- Experimental methodology commit: f09065b
- Dataset documentation commit: 99b5a94

---

## 9 December 2026

### Supervisor Meeting and Ethics

Discussed ethical considerations associated with
the publicly available university complaint dataset.

The ethics form was revised to clarify that no new
human participants will be recruited and unnecessary
demographic information will be excluded.

Prototype testing will use fictional complaints rather
than collecting new personal student information.

The supervisor signed and agreed to the ethics form
and December monthly meeting record.

---

## 10 December 2026

### Dataset Acquisition and Quality Audit

Downloaded the approved primary dataset from Hugging Face
using the published training and testing CSV files.

Implemented AuditDataset.py to examine dataset quality,
label distributions, duplicate records and data leakage.

Verified results:

- Total records: 332
- Original training pool: 273
- Independent testing records: 59
- Complaint categories: 5
- Severity levels: 4
- Unique complaint groups: 186
- Overlapping complaint groups: 0
- Overlapping complaint texts: 0

Generated SHA-256 checksums for dataset verification.

Aggregate audit results were saved in
results/DatasetAudit.txt.

Dataset audit commit: 3905d36

### Privacy Screening and Review

Implemented PrivacyScreening.py to identify potential
personal identifiers and sensitive information.

All 332 complaint descriptions were screened.

No matches were detected against the implemented
automated privacy patterns. This was not treated
as proof of complete anonymisation.

An AI-assisted privacy review was performed and
the decisions were accepted through the student's
preprocessing confirmation.

Review decisions:

- KEEP: 296
- REDACT: 36
- EXCLUDE: 0
- Pending decisions: 0

The privacy review workbook remains stored locally
and excluded from GitHub.

### Dataset Preprocessing

Implemented PrepareDataset.py to apply privacy review
decisions and prepare the dataset for model development.

Removed unnecessary attributes:

- ID
- Timestamp
- Gender
- Semester
- Student_Dept

Retained complaint descriptions, category labels,
severity labels, departmental routing information,
aspects and complaint group identifiers.

Verified preprocessing results:

- Prepared training pool: 273
- Prepared testing records: 59
- Total prepared records: 332
- Retained attributes: 7
- Overlapping complaint groups: 0
- Overlapping complaint texts: 0
- Repeated training texts: 5
- Repeated testing texts: 0

The original dataset files remain unchanged.

Aggregate results were saved in
results/PreprocessingSummary.txt.

### Exploratory Data Analysis

Implemented ExploreDataset.py to analyse the
prepared training dataset.

Generated five high-resolution research figures.

Category distribution:

- Infrastructure: 114
- Technical: 58
- Academic: 48
- Finance: 29
- Administrative: 24

Severity distribution:

- Urgent: 97
- Medium: 79
- High: 75
- Low: 22

Additional findings:

- Primary departments: 10
- Training complaint groups: 153
- Category imbalance ratio: 4.75:1
- Minimum complaint length: 4 words
- Maximum complaint length: 94 words
- Mean complaint length: 17.97 words
- Median complaint length: 15 words
- Largest complaint group: 8 records

Five repeated text occurrences were identified.

No conflicting category labels, severity labels or
complaint group assignments were detected among
the repeated texts.

The independent testing dataset was not used
for exploratory analysis.

### Group-Aware Dataset Splitting

Implemented SplitDataset.py to create reproducible
training and validation datasets.

Removed five redundant complaint text occurrences
from the classification training pool.

Used StratifiedGroupKFold to establish an approximately
80/20 group-aware training and validation split.

Final experimental datasets:

- Training records: 214
- Validation records: 54
- Independent testing records: 59
- Total classification records: 327

No exact-text or complaint-group overlap was detected
between any of the three experimental splits.

Established a consistent category mapping:

- Academic: 0
- Administrative: 1
- Finance: 2
- Infrastructure: 3
- Technical: 4

Recorded dataset checksums and experimental configuration.

The original prepared dataset remains available for
future urgency and departmental routing experiments.

### Baseline Transformer Training

Implemented TrainClassifier.py as a reusable training
pipeline for BERT, DistilBERT and ALBERT.

Shared experimental configuration:

- Training records: 214
- Validation records: 54
- Random seed: 42
- Epochs: 5
- Batch size: 8
- Maximum sequence length: 128 tokens
- Learning rate: 0.00002
- Weight decay: 0.01
- Optimiser: AdamW
- Training precision: FP16 mixed precision
- Model selection: Validation macro F1-score

Hardware and software environment:

- NVIDIA GeForce RTX 5060 Laptop GPU
- Python 3.11.9
- PyTorch 2.11.0+cu128
- Transformers 4.57.0
- Accelerate 1.16.0

### Experiment 1 - BERT

Pretrained model: google-bert/bert-base-uncased

Results:

- Validation accuracy: 77.78%
- Macro precision: 63.70%
- Macro recall: 61.92%
- Macro F1-score: 60.72%
- Total parameters: 109486085
- Trainable parameters: 109486085
- Model weight size: 437.97 MB
- Training runtime: 22.3264 seconds
- Peak allocated GPU memory: 2.0952 GiB
- Best checkpoint: Epoch 4

### Experiment 2 - DistilBERT

Pretrained model: distilbert/distilbert-base-uncased

Results:

- Validation accuracy: 85.19%
- Macro precision: 68.91%
- Macro recall: 71.52%
- Macro F1-score: 68.92%
- Total parameters: 66957317
- Trainable parameters: 66957317
- Model weight size: 267.84 MB
- Training runtime: 20.0725 seconds
- Peak allocated GPU memory: 1.2841 GiB
- Best checkpoint: Epoch 4
- Parameter reduction relative to BERT: 38.84%

### Experiment 3 - ALBERT

Pretrained model: albert/albert-base-v2

Results:

- Validation accuracy: 83.33%
- Macro precision: 69.07%
- Macro recall: 67.78%
- Macro F1-score: 65.83%
- Total parameters: 11687429
- Trainable parameters: 11687429
- Model weight size: 46.75 MB
- Training runtime: 21.8993 seconds
- Peak allocated GPU memory: 0.9894 GiB
- Best checkpoint: Epoch 3
- Parameter reduction relative to BERT: 89.33%

All three models used the same experimental dataset
splits and configured training settings.

No training or validation complaints were truncated.

Pretrained model revisions, dataset checksums and
training histories were recorded for reproducibility.

The independent testing dataset was not used
for training or model selection.

### Comparative Baseline Evaluation

Implemented CompareBaselines.py to reload the saved
models and verify their classification performance.

Recorded accuracy and macro F1-score were reproduced
successfully for all three models.

Generated comparative research figures, category-level
classification reports and confusion matrices.

Correct validation predictions:

- BERT: 42 out of 54
- DistilBERT: 46 out of 54
- ALBERT: 45 out of 54

DistilBERT achieved the highest validation accuracy
and macro F1-score in the initial experiments.

ALBERT achieved the smallest model weight size and
lowest peak allocated GPU memory during training.

### Identified Classification Weakness

All three baseline models failed to classify any
of the five Administrative validation complaints
correctly.

Administrative category F1-score and recall were
zero for all three architectures.

All three models correctly classified the 23
Infrastructure validation complaints.

ALBERT correctly classified all 11 Technical
validation complaints.

These findings establish a research justification
for investigating class-weighted classification loss
and other optimisation strategies.

### Experimental Limitations

- Small dataset and imbalanced complaint categories.
- Only 54 validation records.
- Initial results obtained using one random seed.
- Minor differences in recorded learning-rate progression
  require investigation.
- Inference latency has not yet been measured.
- Independent testing has not yet been completed.
- The initial five-category classification task does not
  fully represent the final eight-category specification.

No final deployment model has been selected.

---

## Next Planned Activities

1. Benchmark CPU and GPU inference latency.
2. Investigate class-weighted classification loss.
3. Assess minority-category classification performance.
4. Investigate layer freezing and parameter-efficient training.
5. Investigate model compression and quantisation.
6. Evaluate alternative sequence lengths.
7. Assess experimental stability using multiple random seeds.
8. Complete independent comparative testing.
9. Present research findings to the supervisor.
10. Prepare the Semester 1 report.
11. Extend classification to the required eight categories.
12. Implement urgency assessment and departmental routing.
13. Develop and integrate the web application.
14. Conduct functional and technical system testing.
15. Complete the final project report and presentation.

---

## Research Integrity

All reported experimental results must originate
from actual executions.

Raw complaint data, privacy review records, confidential
university documents and trained model weights must
remain outside GitHub tracking.

The independent test dataset must not be used for
training, hyperparameter selection or optimisation decisions.

Additional datasets will be considered following
supervisor review.

Experimental limitations and unsuccessful results
will be reported accurately.