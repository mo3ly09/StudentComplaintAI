"""StudentComplaintAI - blinded development severity review preparation.

Select one complaint from each sampled group to reduce the influence of
related descriptions. The workbook contains text only, with original labels
and identifiers kept in a separate private key. No held-out data is read.
"""

from pathlib import Path
import hashlib
import json
import random
import shutil
import tempfile

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.worksheet.table import Table, TableStyleInfo

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data/review/SeverityAudit"
SEED = 42
TEXT = "Complaint_Description"
GROUP = "Complaint_Group_ID"
SEVERITY = "Severity"
LEVELS = ["Low", "Medium", "High", "Urgent"]
SAMPLE = {"Low": 18, "Medium": 12, "High": 12, "Urgent": 12}
GUIDE = [
    ("Purpose", "Diagnostic text-only review. These are proposed project criteria, not verified original dataset annotation rules."),
    ("Low", "Minor inconvenience or improvement request with limited impact and no stated immediate risk."),
    ("Medium", "Meaningful disruption or recurring problem requiring attention, without clear serious or time-critical consequences."),
    ("High", "Substantial disruption, serious impact or significant risk that warrants prompt staff attention."),
    ("Urgent", "Explicit immediate danger, severe imminent harm, or a genuinely time-critical serious situation requiring immediate escalation."),
    ("Ambiguous", "The text does not provide enough context to distinguish severity levels reliably. Do not invent missing facts."),
    ("Confidence", "High: clear evidence; Medium: reasonable but incomplete evidence; Low: substantial uncertainty."),
    ("Review notes", "Briefly explain the textual evidence or uncertainty. Do not add names or other personal details."),
    ("Independence", "Do not open the separate key, original labels or model predictions before completing the workbook. Record any AI assistance honestly."),
    ("Limits", "This review is not an operational emergency assessment and cannot establish that original labels are wrong."),
]


def selectSample(development):
    """Use a reproducible group-level sample and randomise the review order."""
    if development[GROUP].isna().any() or development[TEXT].isna().any():
        raise ValueError("Missing complaint group or description.")
    if set(development[SEVERITY]) != set(LEVELS):
        raise ValueError("Unexpected severity labels.")
    if (development.groupby(GROUP)[SEVERITY].nunique() != 1).any():
        raise ValueError("Mixed-severity group detected; review design requires reconsideration.")
    rng = random.Random(SEED)
    selected = []
    for level in LEVELS:
        subset = development.loc[development[SEVERITY].eq(level)]
        groups = sorted(subset[GROUP].unique())
        if len(groups) < SAMPLE[level]:
            raise ValueError(f"Insufficient groups for {level}.")
        for group in rng.sample(groups, SAMPLE[level]):
            candidates = subset.loc[subset[GROUP].eq(group)]
            # One randomly chosen description represents each selected group.
            selected.append(candidates.iloc[rng.randrange(len(candidates))].to_dict())
    rng.shuffle(selected)
    if len({row[GROUP] for row in selected}) != len(selected):
        raise ValueError("A complaint group was selected more than once.")
    return selected


def textHash(value):
    """Bind each review identifier to its exact source description."""
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def writeWorkbook(selected, path):
    """Export a readable review form without original annotations or hidden keys."""
    book = Workbook()
    sheet = book.active
    sheet.title = "Severity Review"
    sheet.append(["Review ID", "Complaint Description", "Review Severity", "Confidence", "Review Notes"])
    for index, record in enumerate(selected, 1):
        row = index + 1
        sheet.cell(row, 1, f"SR{index:03d}")
        # Force complaint descriptions to be literal strings, never Excel formulas.
        cell = sheet.cell(row, 2, str(record[TEXT]))
        cell.data_type = "s"
        for column in range(1, 6):
            sheet.cell(row, column).alignment = Alignment(vertical="top", wrap_text=True)
        sheet.row_dimensions[row].height = max(48, min(300, 15 * (len(str(record[TEXT])) // 85 + 2)))
    sheet.freeze_panes = "C2"
    for column, width in zip("ABCDE", [14, 84, 22, 16, 65]):
        sheet.column_dimensions[column].width = width
    end = len(selected) + 1
    table = Table(displayName="SeverityReviewTable", ref=f"A1:E{end}")
    table.tableStyleInfo = TableStyleInfo(name="TableStyleMedium2", showRowStripes=True)
    sheet.add_table(table)
    for column, choices in [("C", LEVELS + ["Ambiguous"]), ("D", ["High", "Medium", "Low"])]:
        validation = DataValidation(type="list", formula1='"' + ','.join(choices) + '"', allow_blank=True)
        validation.showErrorMessage = True
        validation.errorTitle = "Invalid review value"
        validation.error = "Select one of the listed values."
        validation.errorStyle = "stop"
        sheet.add_data_validation(validation)
        validation.add(f"{column}2:{column}{end}")
    guide = book.create_sheet("Review Guide")
    guide.append(["Criterion", "Working definition or instruction"])
    for heading, definition in GUIDE:
        guide.append([heading, definition])
    guide.column_dimensions["A"].width = 23
    guide.column_dimensions["B"].width = 105
    guide.freeze_panes = "B2"
    for cell in guide[1]:
        cell.fill = PatternFill("solid", fgColor="203A52")
        cell.font = Font(bold=True, color="FFFFFF")
    for row in guide.iter_rows(min_row=2):
        guide.row_dimensions[row[0].row].height = 36
        for cell in row:
            cell.alignment = Alignment(vertical="center", wrap_text=True)
    book.save(path)


def main():
    """Verify development inputs and save the private workbook and review key."""
    from evaluation import EvaluateSeverityBaselines as baseline

    if OUTPUT.exists():
        raise FileExistsError(f"Existing review directory must be preserved: {OUTPUT}")
    sources, fingerprints = baseline.loadSources(baseline.dataFolder, baseline.sourceFiles)
    train, valid, removed = baseline.restoreSeverity(sources)
    development = pd.concat([train, valid], ignore_index=True)
    if (len(train), len(valid), removed, development[GROUP].nunique()) != (214, 54, 5, 153):
        raise ValueError("Unexpected development split structure.")
    expected = {"Low": 18, "Medium": 42, "High": 39, "Urgent": 54}
    observed = development.groupby(SEVERITY)[GROUP].nunique().to_dict()
    if observed != expected:
        raise ValueError("Group distribution differs from the verified diversity audit.")
    selected = selectSample(development)
    key = {"Experiment": "SeverityAnnotationReview", "RandomSeed": SEED,
           "Selection": "One randomly selected description per sampled group",
           "SourceChecksums": fingerprints, "ProposedReviewCriteria": dict(GUIDE),
           "OriginalSeverityCounts": SAMPLE,
           "Records": [{"ReviewID": f"SR{i:03d}", "OriginalSeverity": str(row[SEVERITY]),
                        "ComplaintGroup": str(row[GROUP]), "DescriptionSHA256": textHash(str(row[TEXT]))}
                       for i, row in enumerate(selected, 1)]}
    # Create both outputs in a temporary private directory. Never overwrite a review.
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix="SeverityAudit-", dir=OUTPUT.parent))
    try:
        writeWorkbook(selected, temporary / "SeverityReview.xlsx")
        (temporary / "SeverityReviewKey.json").write_text(json.dumps(key, indent=4, allow_nan=False), encoding="utf-8")
        for name, fingerprint in fingerprints.items():
            if baseline.checksum(baseline.dataFolder / baseline.sourceFiles[name][0]) != fingerprint:
                raise ValueError("A source file changed during review preparation.")
        if OUTPUT.exists():
            raise FileExistsError("Review directory appeared during preparation; refusing to overwrite.")
        temporary.rename(OUTPUT)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    print("STUDENT COMPLAINT AI - SEVERITY ANNOTATION REVIEW")
    print(f"Development records: {len(development)}")
    print(f"Distinct development groups: {development[GROUP].nunique()}")
    print(f"Review records: {len(selected)}")
    print(f"Distinct review groups: {len({row[GROUP] for row in selected})}")
    print("Original severity labels excluded from the review workbook.")
    print("Source checksums unchanged. No training, test access or relabelling.")
    print(f"Review workbook: {OUTPUT / 'SeverityReview.xlsx'}")
    print("Private review key saved separately. Do not open until review is complete.")


if __name__ == "__main__":
    main()
