# Step 54 — Secondary dataset screening

## Status: prepared; actual data audit pending data-use confirmation

The supervisor's email recommends the Hugging Face dataset first and identifies Omar Sobhy's Kaggle dataset as a secondary candidate for experimentation and validation. Retain the completed five-category experiments, 59-record independent holdout, and 268-record eight-category review (258 candidate labels, 10 unresolved). The eight-category assessment failed the screening minimum for Assessment, Registration and Library. Do not fabricate labels or alter the existing holdout.

The saved 9 December ethics form explicitly describes the Al Amin Hugging Face source, excluding demographics, screening identifying/sensitive text, and fictional demo testing. The November meeting record supports reviewing candidate Kaggle datasets. It does not independently verify expanded ethics scope. The Kaggle listing describes an anonymous electronic survey but does not document explicit reuse terms in the visible description; its licence is listed as Other (specified in description). Age metadata includes values below 18. Confirm scope/exemption and reuse permission rather than assume either. Avoid sharing raw records or permission evidence publicly.

Source: https://www.kaggle.com/datasets/omarsobhy14/university-students-complaints-and-reports
Publisher: Omar Sobhy. Version 2 data card. Archive member: Datasetprojpowerbi.csv, 182,832 bytes in the supplied ZIP. Public explorer statistics suggest 1,005 records and 1,001 unique reports; this kit does not establish those counts independently for the uploaded file.

## Install and verify without opening real data

Extract this ZIP into the existing StudentComplaintAI root. No prior files are replaced. Run:

```powershell
python -m unittest evaluation.VerifySecondaryDatasetAudit -v
```

Expected: 8 tests, OK. Tests use invented data only. No archive or research data is included in this kit.

## Run actual aggregate audit only after both confirmations

Retain actual evidence of (1) institutional ethics scope confirmation or appropriate amendment and (2) dataset-owner reuse terms/permission, locally and outside Git. File presence is a procedural gate, not authentication; do not substitute invented documents. If either is unresolved, stop after the fictional tests. The researcher has reported having the permissions, but the earlier example PDF paths were not present. If both permissions really have been obtained, the researcher may instead explicitly attest to both using the documented confirmation flags below. This is recorded as self-reported, not independently verified.

After confirmation, adapt these paths to the actual archive and evidence files:

```powershell
python -m evaluation.SecondaryDatasetAudit --archive "$HOME\Downloads\archive (3).zip" --scope-confirmation "C:\Path\To\ActualScopeConfirmation.pdf" --reuse-confirmation "C:\Path\To\ActualReusePermission.pdf" --record
```

Alternatively, only if BOTH approvals really have been obtained, record explicit researcher attestations without inventing or supplying placeholder permission files:

```powershell
python -m evaluation.SecondaryDatasetAudit --archive "$HOME\Downloads\UniversityStudentsComplaintsKaggle.zip" --confirm-ethics-scope --confirm-reuse-permission --record
```

The report distinguishes self-reported confirmation from the presence of documentary evidence. Neither mode verifies permissions independently.

The script reads the archive in memory without extracting it, ignores demographic values in the analysis, and reports aggregate counts, an archive checksum, and limitations only. No raw complaints, publisher genre strings, student demographics, or private approval references are printed. The report is `results/secondaryDatasetAudit/SecondaryDatasetAudit.json`. It refuses to replace an existing report.

No training is performed. It does not establish near-duplicate groups, cross-source overlap, appropriate labels, permission authenticity, real-world provenance or suitability for training. Separate privacy screening, group-aware overlap checking without opening the original held-out test during development, human-reviewed annotation, and a fresh eight-category readiness assessment must precede any modelling. Do not use the original five-category test set as an eight-category test.
