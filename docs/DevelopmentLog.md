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

Discussed the selection of suitable university complaint
datasets, transformer-based classification models, web
application integration and GitHub documentation.

### Agreed Actions

- Review the approved project specification.
- Research suitable university complaint datasets.
- Present the shortlisted datasets for supervisor approval.
- Maintain regular development records using GitHub.

---

## 30 November 2026

### Dataset Selection and Supervisor Feedback

The supervisor recommended the University Students
Complaints dataset from Hugging Face as the primary
source for the initial machine learning experiments.

The remaining shortlisted datasets were identified as
potential sources for future experimentation.

### Model Selection

The supervisor recommended investigating and comparing:

- BERT
- DistilBERT
- ALBERT

The experiments will investigate both classification
performance and computational efficiency.

### Required Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-score
- Number of model parameters
- Model size
- Inference time

Model optimisation and compression will also be
investigated following the initial baseline experiments.

---

## 8 December 2026

### Development Environment Setup

- Created the private StudentComplaintAI repository.
- Installed and configured Git for Windows.
- Cloned the repository to the local development machine.
- Installed Python 3.11.9.
- Created an isolated Python virtual environment.
- Verified NVIDIA RTX 5060 hardware availability.
- Identified approximately 8 GB of GPU memory.
- Identified 31.4 GB of available system RAM.
- Installed PyTorch and the required machine learning
  libraries.
- Successfully verified core library imports.
- Confirmed that no broken package dependencies
  were detected.

### Project Documentation

- Established the project directory structure.
- Created the main project README.
- Recorded installed Python package versions.
- Configured Git exclusion rules to protect raw data,
  confidential documents and trained model files.
- Documented the approved primary dataset.
- Prepared the initial comparative experimental plan.

### Development Evidence

- Project foundation commit: fe4a7da
- Experimental methodology commit: f09065b
- Dataset documentation commit: 99b5a94

---

## 9 December 2026

### Supervisor Meeting and Ethics

Discussed the ethical requirements associated with
using the publicly available university complaint
dataset.

The ethics documentation was revised to clarify
that no new human participants will be recruited
and that unnecessary demographic information will
be excluded from the model development process.

Prototype testing will use fictional complaints
rather than collecting new personal student data.

The supervisor signed and agreed to the ethics
form and December monthly meeting record.

---

## 10 December 2026

### Dataset Acquisition

Downloaded the approved primary dataset from
Hugging Face using the published training and
testing CSV files.

The original dataset files are retained locally
and protected from GitHub uploads.

### Dataset Quality Audit

Implemented the AuditDataset.py script to examine
dataset quality, label distributions, duplicate
records and possible data leakage.

Verified the following:

- Total complaint records: 332
- Original training records: 273
- Original testing records: 59
- Complaint categories: 5
- Severity levels: 4
- Unique complaint groups: 186
- Overlapping complaint groups: 0
- Overlapping complaint texts: 0

SHA-256 checksums were generated to document
the dataset versions used in the experiments.

The aggregate audit results were saved in
results/DatasetAudit.txt.

Dataset audit commit: 3905d36

### Privacy Screening

Implemented PrivacyScreening.py to identify
potential personal identifiers and sensitive
information within complaint descriptions.

The automated screening examined all 332
records and detected no matches against
the implemented privacy patterns.

Automated screening was not treated as proof
of complete anonymisation.

### Privacy Review

A local privacy review workbook was generated
and completed using an AI-assisted review
process with student confirmation through
the preprocessing execution.

Review decisions:

- KEEP: 296 records
- REDACT: 36 records
- EXCLUDE: 0 records
- Pending decisions: 0 records

Specific institutional and potentially identifying
references were generalised where appropriate.

The original privacy review workbook remains
excluded from GitHub.

### Dataset Preprocessing

Implemented PrepareDataset.py to apply the
privacy review decisions and prepare the
dataset for transformer-based classification.

The following unnecessary attributes were removed:

- ID
- Timestamp
- Gender
- Semester
- Student_Dept

The prepared dataset retains complaint text,
classification labels, severity labels,
departmental routing information, aspects
and complaint group identifiers.

### Verified Preprocessing Results

- Prepared training pool: 273 records
- Prepared testing dataset: 59 records
- Total prepared records: 332
- Retained attributes: 7
- Overlapping complaint groups: 0
- Overlapping complaint texts: 0
- Repeated training texts: 5
- Repeated testing texts: 0

The prepared dataset files were saved locally.

Aggregate preprocessing results were recorded
in results/PreprocessingSummary.txt.

The original published dataset files remain
unchanged.

### Identified Research Considerations

The dataset has an imbalanced category
distribution and a relatively small number
of independent complaint groups.

Repeated training texts require examination
before creating the validation split.

The initial experiments will investigate the
five original categories. The final project
will retain all eight categories specified
in the approved project specification.

---

## Next Planned Activities

1. Conduct exploratory data analysis.
2. Generate research-quality statistical figures.
3. Investigate repeated training complaint texts.
4. Create a reproducible group-aware validation split.
5. Verify GPU-based model execution.
6. Train the BERT baseline model.
7. Train and evaluate DistilBERT.
8. Train and evaluate ALBERT.
9. Compare model performance and efficiency.
10. Investigate model optimisation techniques.
11. Present initial experimental results to the supervisor.

---

## Research Integrity

All reported experimental results must originate
from actual executions.

Raw complaint data, privacy review records,
confidential university documents and trained
model weights must not be uploaded to GitHub.

The independent test dataset must not be used
for model training or hyperparameter selection.

Additional datasets will be considered after
reviewing the initial experimental results
with the supervisor.