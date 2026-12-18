# Step 56 — Targeted secondary development screening

The researcher has recorded self-reported expanded ethics scope and dataset reuse permission; this is not independently verified. The saved secondary aggregate audit reports 1,005 rows, 999 normalised unique nonempty texts and 11 original publisher genres. The primary eight-category feasibility screen found insufficient distinct groups for Assessment, Registration and Library.

This stage counts text-only candidate cues for those three categories; it does not create labels, trust publisher genres, collect new data, or use demographics as features. It opens only the secondary archive matching the recorded audit and the original checksum-pinned development pool. The held-out five-category test set remains untouched. No actual data are included in this package.

## Verification and run

Extract into the existing StudentComplaintAI project root. Run:

```powershell
python -m unittest evaluation.VerifySecondaryTargetScreen -v
```

Expected: 4 tests, OK. All tests use fictional input.

```powershell
python -m evaluation.SecondaryTargetScreen --archive "$HOME\Downloads\UniversityStudentsComplaintsKaggle.zip" --record
```

The report `results/secondaryDatasetAudit/SecondaryTargetScreen.json` contains only aggregate counts and prior data-use confirmation metadata. Do not commit raw archives or local complaint data. An existing report is preserved.

## Method and limitations

Normalised duplicate texts are deduplicated. Character 3–5-gram TF-IDF cosine similarity at 0.82 with connected components groups candidate near-duplicates jointly with the primary development pool. Its established complaint group links are retained. This is a provisional heuristic, not evidence of independent complaint groups, and misses semantically similar paraphrases or may link unrelated records. Targeted cue matches are potential review candidates only. Groups touching primary development or containing a detected privacy cue are excluded from the shortlist count. The regex privacy screen is incomplete and may flag nonidentifying text. Human privacy screening/redaction and group verification must precede annotation or training. Only candidate groups with a genuinely distinct primary issue should be annotated; do not force all candidate cues into the target categories.

No inference about real-world accuracy or dataset authenticity can be made from these counts. Targeted development sampling is not an unbiased external validation dataset. Existing five-category model evidence and independent holdout remain intact. A new eight-category experiment needs a group-disjoint development and evaluation design, source-overlap controls, transparent data selection, and independent label checks.
