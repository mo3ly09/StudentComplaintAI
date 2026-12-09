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
classification, machine learning model development,
web application integration and GitHub documentation.

### Agreed Actions

- Review the approved project specification.
- Research appropriate university complaint datasets.
- Present shortlisted datasets for supervisor approval.
- Maintain regular development records through GitHub.

---

## 30 November 2026

### Dataset Selection and Supervisor Feedback

The supervisor recommended the University Students
Complaints dataset from Hugging Face as the primary
source for the initial machine learning experiments.

Other shortlisted datasets were retained for possible
future experimentation and validation.

### Model Selection

The supervisor recommended comparing three pretrained
transformer architectures:

- BERT
- DistilBERT
- ALBERT

The experiments will examine classification performance,
model optimisation and computational efficiency.

### Required Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-score
- Number of model parameters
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
- Identified the NVIDIA RTX 5060 graphics card.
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

Project foundation commit: fe4a7da

Experimental methodology commit: f09065b

Dataset documentation commit: 99b5a94

---

## 9 December 2026

### Supervisor Meeting and Ethics

Discussed ethical considerations associated with the use
of the publicly available university complaint dataset.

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
using the original published training and testing CSV files.

Implemented AuditDataset.py to examine dataset quality,
label distributions, duplicate records and data leakage.

Verified results:

- Total records: 332
- Training pool: 273
- Independent testing records: 59
- Complaint categories: 5
- Severity levels: 4
- Unique complaint groups: 186
- Overlapping complaint groups: 0
- Overlapping complaint texts: 0

Generated SHA-256 checksums to record dataset integrity.

Aggregate results were saved in results/DatasetAudit.txt.

Dataset audit commit: 3905d36

### Privacy Screening

Implemented PrivacyScreening.py to identify potential
personal identifiers and sensitive information.

All 332 complaint descriptions were screened.

No matches were detected against the implemented
automated privacy patterns.

Automated screening was not treated as proof of
complete anonymisation.

### Privacy Review

An AI-assisted privacy review was completed and the
proposed decisions were accepted through the student's
preprocessing confirmation.

Review decisions:

- KEEP: 296
- REDACT: 36
- EXCLUDE: 0
- Pending decisions: 0

Potentially identifying institutional and personal
references were generalised where appropriate.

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

Retained complaint descriptions, classification labels,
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

Original dataset files remain unchanged.

Aggregate preprocessing results were saved in
results/PreprocessingSummary.txt.

### Exploratory Data Analysis

Implemented ExploreDataset.py to investigate the
characteristics of the prepared training pool.

The analysis examined 273 records and generated
five high-resolution research figures.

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

Five repeated training text occurrences were identified.

No conflicting category labels, conflicting severity
labels or inconsistent group assignments were detected
among the repeated texts.

The independent testing dataset was not used for
exploratory analysis.

### Duplicate Removal and Dataset Splitting

Implemented SplitDataset.py to create reproducible
training and validation datasets.

Removed five redundant complaint text occurrences
from the classification training pool after confirming
category and group consistency.

Used StratifiedGroupKFold to create an approximately
80/20 training and validation split within the unique
training pool.

Final experimental dataset:

- Original training pool: 273
- Removed repeated occurrences: 5
- Unique training pool: 268
- Final training records: 214
- Final validation records: 54
- Independent testing records: 59
- Total classification records: 327

Data leakage verification:

- Training vs Validation: 0 group and text overlaps
- Training vs Testing: 0 group and text overlaps
- Validation vs Testing: 0 group and text overlaps

Established a consistent category label mapping:

- Academic: 0
- Administrative: 1
- Finance: 2
- Infrastructure: 3
- Technical: 4

Saved the experimental configuration, distribution
statistics and SHA-256 checksums.

All three transformer models will use the same
experimental dataset splits.

The original prepared dataset remains unchanged
for future urgency and departmental routing experiments.

### Research Limitations

The primary dataset has a relatively small number
of independent complaint groups and an imbalanced
category distribution.

The initial experiments use five original categories.
The final application will retain the eight categories
specified in the approved project specification.

Macro-averaged evaluation metrics will be used alongside
accuracy to account for differences in category frequency.

---

## Next Planned Activities

1. Verify GPU execution and transformer compatibility.
2. Train the BERT baseline classification model.
3. Train the DistilBERT classification model.
4. Train the ALBERT classification model.
5. Compare validation performance.
6. Investigate parameter-efficient fine-tuning.
7. Investigate model compression and quantisation.
8. Measure model parameters, storage and inference time.
9. Complete independent comparative testing.
10. Present initial experimental findings to the supervisor.
11. Prepare the Semester 1 report.
12. Develop the web application and integrate the models.

---

## Research Integrity

All reported experimental results must originate from
actual executions.

Raw complaint data, privacy review records, confidential
university documents and trained model weights must not
be uploaded to GitHub.

The independent test dataset must not be used for model
training, hyperparameter selection or optimisation decisions.

Additional datasets will be considered following the
supervisor's review of the initial experimental findings.