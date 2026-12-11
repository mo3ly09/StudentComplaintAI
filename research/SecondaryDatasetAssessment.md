# Secondary Dataset Assessment

**Project:** StudentComplaintAI  
**Assessment date:** 11 December 2026  
**Status:** Preliminary metadata review; additional dataset use not authorised.

## Purpose

The current five-category classifier has been evaluated using the Al Amin University Students Complaints dataset. The purpose of this assessment is to identify potential complementary data sources that could improve the coverage and diversity of university complaints, particularly Administrative complaints, without compromising the established independent evaluation.

The earlier multiple-seed experiment found that the class-weighted INT8 DistilBERT configuration obtained a mean pooled macro F1 of 64.12%, but mean Administrative recall remained 4.17%. These results justify investigating data coverage and label quality rather than assuming further model optimisation alone will resolve the minority-category weakness.

## Existing research dataset

Al Amin's University Students Complaints dataset is the primary source. Its public dataset card describes 332 English-language records, five complaint categories, four severity levels and departmental annotations, under CC BY 4.0. The project retains its established 268-record development set after duplicate removal and separate 59-record held-out test set.

Source: https://huggingface.co/datasets/alaminxpro/university-students-complaints

## Candidate sources

| Candidate | Relevance | Evidence and limitations | Proposed use |
| --- | --- | --- | --- |
| Omar Sobhy, University Students Complaints & Reports | Direct university complaint/report domain; highest priority for further assessment | A public third-party analysis identifies a free-text Reports field. The publisher's complete description, record count, source provenance, annotation quality and reuse permission could not be verified in this review. A third-party metadata index reports the licence as Other (specified in description). | Conditional candidate for complaint-domain data and Administrative diversity; no supervised use until valid labels and permissions are confirmed. |
| An-Najah National University, Arabic University Chatbot QA | University intent routing; complementary to registration, academic and student service queries | Publisher describes a multilingual, multi-label university intent-routing task with 20 intents; the associated model card for release v0.4.0 describes synthetic data. This is not a verified real-world complaint corpus or a direct match for the English five-category task. Confirm the exact dataset revision, licence and provenance before use. | Complementary intent/routing research only; not a direct replacement for the primary complaint dataset. |
| YogaSWD, Indonesian Campus Complaints & Aspirations Corpus | University complaint and aspiration domain; potentially useful for future multilingual investigation | The public description identifies Indonesian complaint text and reports masking of personal identifiers. Current release size, label definitions, data generation/collection method and licence require direct verification. The current English uncased models are not a validated Indonesian-language solution. | Reserve alternative only; no direct pooling with English training data. |

## Selection criteria and gate

Before any additional data is downloaded for modelling or otherwise processed, obtain confirmation that its intended use is within the project ethics scope, or obtain an appropriate amendment. Then document:

1. Publisher, collection method, release version, licence and permission to use.
2. Language, unit of observation, exact row counts and fields.
3. Whether labels are original human annotations, inferred labels or synthetic labels.
4. Category definitions and explicit mapping to the existing five classes or proposed finer taxonomy.
5. Privacy risks, data minimisation and redaction requirements.
6. Exact and near-duplicate detection and complaint-group separation.
7. Genuine Administrative diversity, not merely more paraphrases of the same complaint.
8. An evaluation protocol that keeps the original independent test set untouched during development.

## Provisional decision

Retain the approved primary dataset and existing label definitions. Investigate the Omar Sobhy source first at the documentation level. Treat the An-Najah corpus as complementary intent-routing material and the Indonesian corpus as a reserve option. No candidate is approved for training, evaluation or integration on the basis of this review alone.

No external dataset files were downloaded or merged for this assessment. No original complaint labels or model files were modified. The independent test data were not used.

The signed ethics form described the Al Amin dataset and fictional prototype test examples. Supervisor permission to undertake independent project work does not establish that this specific data-use scope has been expanded. Further experiments using the existing authorised dataset may continue under the established restrictions.

## Sources

- Al Amin, University Students Complaints dataset: https://huggingface.co/datasets/alaminxpro/university-students-complaints
- Sobhy, University Students Complaints & Reports: https://www.kaggle.com/datasets/omarsobhy14/university-students-complaints-and-reports
- NicheDB, secondary listing metadata (licence indication only): https://nichedb.dev/i/752397852
- lu-well, third-party analysis of Sobhy's dataset (Reports field evidence, not original annotation authority): https://github.com/lu-well/NLP-Data-Analysis
- An-Najah National University, Arabic University Chatbot QA: https://huggingface.co/datasets/NajahUniv/arabic-univeristy-chatbot-qa
- An-Najah National University, associated intent classifier model card: https://huggingface.co/NajahUniv/AraUni-Granite-97M-Intent-Classifier
- YogaSWD, Indonesian Campus Complaints & Aspirations Corpus: https://huggingface.co/datasets/YogaSWD/indonesian-campus-complaints
- Internal project evidence: dated ethics form (9 December 2026); multiple-seed stability experiment (Step 25); matched deployment benchmark (Step 26).
