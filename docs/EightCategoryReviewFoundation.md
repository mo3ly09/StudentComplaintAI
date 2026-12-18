# Eight-category development annotation foundation

## Purpose and boundaries

The supervisor's specification names Academic, Assessment, Registration, Fees, Facilities, IT, Library and Student Services. The original dataset has Academic, Administrative, Finance, Infrastructure and Technical labels. A renamed output, department-to-category mapping, or model-generated pseudo-label is not evidence of an eight-category supervised classifier.

The existing feasibility audit reports 273 development-pool rows, 268 unique texts, five repeated texts and 153 complaint groups. Assessment has no dedicated original label; the Registrar routing indicator represents only one original group. Routing indicators do not establish category ground truth. The existing five-class research experiments, live application, trained models, and independent test set are intentionally unchanged.

This is a separate, private annotation extension using the already authorised development pool only. It does not collect any new data, retrain models, use the previously held-out records, or establish eight-class predictive performance. Obtain specific approval before processing additional datasets and agree the changed annotation protocol with the supervisor/ethics reviewer as appropriate.

## Files

- `evaluation/EightCategoryReview.py`: pinned-source preparation, local review application, aggregate readiness assessment.
- `evaluation/templates/EightCategoryReview.html` and `evaluation/static/EightCategoryReview.css`: standalone review interface.
- `evaluation/VerifyEightCategoryReview.py`: fictional-only unit and interface tests.

No original project files are replaced. No research data or model is present in this extension.

## Start on Windows

From the project root with the existing virtual environment active (Flask and scikit-learn are already required by the project):

```powershell
python -m evaluation.VerifyEightCategoryReview
python -m evaluation.EightCategoryReview prepare --method human
```

The first command tests only invented fixtures. The second must pass source integrity, source counts and Git-ignore checks before creating a review. Expected preparation counts are 273 original records, 268 review records, 153 groups and zero new labels. Preparation refuses to overwrite an existing state or report. Stop if it reports a checksum, Git-ignore or count error. Do not bypass those checks.

Select the method honestly at creation: `human` for direct human annotation; `human-assisted` for human annotation with permitted assistance and meaningful human examination of every record; `ai-draft` for AI-only drafts (ineligible for the training-readiness screen). Do not use external tools with private data without appropriate permission. If annotation plans change, document the alteration and seek guidance rather than altering the state metadata by hand.

## Review

```powershell
python -m evaluation.EightCategoryReview serve
```

Open http://127.0.0.1:5001 in a local browser. Do not expose this server to a network. Prefer a clean browser profile without extensions that can access the page. The app hides original category, department, grouping and model predictions, presents a deterministic shuffled sequence of unique complaint texts, and gives definitions and fictional examples. Read the primary issue in each text. Choose one category and a confidence level; use Unclear for insufficient or ambiguous information and Out of scope when nothing fits. Explain low-confidence, unclear or excluded records. Avoid copying raw text or identifiers into notes.

Save each page before navigating. You may stop the local server with Ctrl+C and resume using the serve command. Do not start multiple review servers writing to the same file. Decisions are saved to an ignored local path, `data/review/EightCategoryReview/ReviewDecisions.json`. Keep it private; do not commit it or share screenshots containing complaint text. Keep a secure local backup if authorised.

## Readiness

Stop the review server before assessing. Run:

```powershell
python -m evaluation.EightCategoryReview assess
```

The output contains aggregate counts only. Unreviewed, low-confidence and unclear records block readiness until genuinely resolved; explicit out-of-scope decisions are excluded. Never change a label solely to make a category sufficiently populated. The report counts distinct original complaint groups per proposed category, not merely records. A provisional screening floor of five distinct groups per category and complete coverage in three group-disjoint development folds is used as a practical initial check, not a statistical adequacy criterion. Passing does not establish representativeness, generalisation, or independently verified gold labels. The review method is self-reported. Independent human review and a suitable independent test protocol should be planned before reporting final eight-class performance.

If one or more categories lack evidence, share the aggregate counts only with the supervisor. Do not fabricate examples, split complaint groups, recycle held-out records, or invent labels to satisfy the screen. An additional suitably labelled, authorised dataset or a revised approved project scope may be necessary.

Once the review and aggregate assessment are genuinely final, record the aggregate evidence with:

```powershell
python -m evaluation.EightCategoryReview record
```

That command will not overwrite an earlier record. Commit only the code, documentation and aggregate verification/preparation/readiness reports, after inspecting them for sensitive content. The original source, private reviews, raw and processed data, model files, secrets and local application database must not enter Git. There is no eight-category model training or application migration in this step.

## Project evidence

- [Existing category feasibility audit](https://github.com/AAlyZeroDay404/StudentComplaintAI/blob/204d616/results/categoryFeasibility/CategoryFeasibilitySummary.json)
- [Target category indicators (not ground truth)](https://github.com/AAlyZeroDay404/StudentComplaintAI/blob/204d616/results/categoryFeasibility/TargetCategoryIndicators.csv)
- [Secondary dataset assessment and scope](https://github.com/AAlyZeroDay404/StudentComplaintAI/blob/204d616/research/SecondaryDatasetAssessment.md)
- [Published primary dataset](https://huggingface.co/datasets/alaminxpro/university-students-complaints)
