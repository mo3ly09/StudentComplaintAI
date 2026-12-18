# Step 57 — Bounded secondary targeted review

The initial screened secondary candidate groups (not verified labels) were 75 Assessment, 2 Registration and 11 Library. The most serious gap is Registration. This package widens Registration cues to registration-adjacent phrases such as course availability and administrative records. These are screening cues only, not evidence of an actual registration complaint. Do not change category definitions, relabel unrelated records, or force a result.

The researcher explicitly self-reported scope and reuse confirmation in the prior aggregate audit; formal independent verification is still absent. The archive remains local; no real records are included in this package.

## Run

Extract into the existing StudentComplaintAI project root. Stop any prior review server. Verify with fictional-only tests:

```powershell
python -m unittest evaluation.VerifySecondaryTargetReview -v
```

Expected: 4 tests, OK.

Prepare:

```powershell
python -m evaluation.SecondaryTargetReview prepare --archive "$HOME\Downloads\UniversityStudentsComplaintsKaggle.zip"
```

Serve:

```powershell
python -m evaluation.SecondaryTargetReview serve --archive "$HOME\Downloads\UniversityStudentsComplaintsKaggle.zip"
```

Open http://127.0.0.1:5002. Review every selected record. At most 24 Registration, 12 Library, 12 Assessment cue-stratum groups are selected (maximum four pages at 12 records per page). A cue stratum is hidden in the UI to reduce anchoring; label any of the eight categories, or Unclear/Out of scope. Review privacy locally before selecting a category. If identifying or sensitive information remains, choose Out of scope and give the note "Privacy exclusion" without copying details. Never share complaint text, screenshots of records, local review files or private approval documents. Provisional local phrase suggestions can be wrong; read every selected complaint. Save every page.

Selection uses the previous checksum-verified secondary archive, reproducible grouping with TF-IDF connected components, and existing primary development group links. It excludes any group touching primary development or containing a detected privacy cue. Direct Registration cues are prioritised, then broader ones; the rest use a seeded group order. One representative per group across all strata avoids counting different versions of the same issue as separate groups. Privacy and grouping heuristics remain incomplete; independent checking is required. No publisher genres or demographics are used for selection. The original 268 decisions are not altered. Existing private state cannot be overwritten by prepare. No complaint text is persisted by this tool (only local state IDs and human decisions/notes), and users must not paste private details into notes.

After completion, press Ctrl+C and run:

```powershell
python -m evaluation.SecondaryTargetReview assess --archive "$HOME\Downloads\UniversityStudentsComplaintsKaggle.zip"
```

Share only aggregate output. The combined coverage report counts qualified High/Medium labels in distinct heuristic groups, checks multi-label group conflicts, and retains but does not count unresolved/excluded decisions. The original unresolved records are preserved. Record the aggregate result (without overwriting) only after finishing review with action record instead of assess. No training or independent test access occurs. Provisional minimum coverage is not sufficient to establish real-world predictive accuracy; the targeted selection is not an independent validation dataset. If Registration remains insufficient, report this and seek genuinely suitable data or agree an alternative scope with the supervisor.
