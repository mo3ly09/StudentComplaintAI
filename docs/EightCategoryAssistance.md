# Local eight-category annotation assistance

## Purpose

Speed up the existing 268-record private annotation review without requiring a researcher to send complaints to an external service or type every category manually. This extension adds a deterministic, handcrafted NLP phrase-rule assistant for the eight categories. It is not the trained classifier that the final project requires. It makes provisional category suggestions from the complaint text alone, without using original labels, routing labels, group IDs, saved reviewer decisions, or previously trained models.

The assistant uses weighted text cues, abstains when no sufficiently strong cue is present, and abstains when competing cues are close. This is a heuristic, not a validated probability or measure of correctness. It may miss synonyms, misspellings, context, or genuinely ambiguous cases. The researcher must read every record, confirm or correct the category, and independently choose reviewer confidence. No blanket confirmation or automatically saved draft is supported. The eight-category experiment has not yet been trained or independently evaluated.

The supervisor's approval of AI-assisted annotation was reported by the researcher; this extension does not establish independent ethics approval. Retain the approval and describe both prior AI assistance and this local rule-based procedure accurately in the project methodology. The state records the overall human-assisted method, not per-record assistance provenance.

## Install and run

Stop the annotation server using Ctrl+C. Extract the archive into the existing StudentComplaintAI project root and allow replacement of the three existing code/UI files in the archive. New tests, the suggestions module and documentation are included. No data, saved decisions, models, live application files, or previous aggregate results are included or modified by extraction.

Run the fictional-only verification:

```powershell
python -m unittest evaluation.VerifyEightCategoryReview evaluation.VerifyEightCategoryAssistance -v
```

Expected: 16 tests, OK. Then run:

```powershell
python -m evaluation.EightCategoryReview assess
python -m evaluation.EightCategoryReview serve
```

Verify that the assessment contains the human-assisted method and the previously saved count (12 at this development checkpoint). Do not run prepare again. Open http://127.0.0.1:5001/?page=2.

## Review workflow

Read each complaint. If the suggestion is appropriate and you are confident, select Use · High; if appropriate but some ambiguity exists, select Use · Medium. These buttons set the category and your selected reviewer confidence locally but do not send or save anything. Review the form values. If the suggestion is wrong, select the correct category and confidence manually. If there is no suggestion, classify independently or record Unclear/Out of scope as appropriate. Explain low-confidence, unclear or excluded cases according to the existing review rules.

Click Save and continue at the bottom of each page. Only explicitly entered and valid decisions are saved. Existing decisions are shown without new suggestions. You may stop, resume, and correct previously saved records. Do not run multiple servers on the same private review state. The 12 decisions previously saved will not be altered by installing or launching the extension. Reviewer confidence is not an NLP model score.

Keep all complaint text and private review state on your machine. Do not share screenshots containing records, notes, or private data. Once all records have genuinely been reviewed, stop the server, run the assess command, and share only aggregate counts. Do not force labels solely to meet the category coverage screen.

## Evidence and limitations

The original synthetic tests and new fictional-only tests verify taxonomy coverage, abstention, boundary handling, local rendering, explicit saving, preservation of saved decisions, and correct method gating. They are not predictive accuracy tests. The actual source checksum and review count are verified on the researcher's machine, not in the development sandbox. The original preparation report and historical method-change backup remain historical records. No new dataset, holdout data or trained model is opened, and no research outcome is claimed by this extension.

See the original EightCategoryReviewFoundation.md and the [category feasibility audit](https://github.com/AAlyZeroDay404/StudentComplaintAI/blob/204d616/results/categoryFeasibility/CategoryFeasibilitySummary.json).
