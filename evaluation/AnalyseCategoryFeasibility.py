"""StudentComplaintAI - feasibility analysis of the proposed eight categories.

Author: Mohammed Aly
Module: 6500CSQR - Final Year Project
Supervisor: Dr. Hafeez Ur Rehman

Inspect existing development annotations and their coverage. Department
assignments are routing annotations, not newly verified complaint categories.
No held-out records, model training or automatic relabelling are involved.
"""

from pathlib import Path
import hashlib
import json
import unicodedata

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/processed/trainPool.csv"
OUTPUT = ROOT / "results/categoryFeasibility"
EXPECTED = "c5045648cbd3d19bc563d7b28312e67779d67c0d4e49bfebef9f25335f0629f7"
COLUMNS = ["Complaint_Description", "Category", "Primary_Department", "Complaint_Group_ID"]
CATEGORIES = {"Academic", "Administrative", "Finance", "Infrastructure", "Technical"}
DEPARTMENTS = {"Maintenance", "IT", "Department Head", "Transport & Parking", "Finance",
               "Student Welfare", "Library", "Proctorial", "Registrar", "Canteen"}

# These are exploratory indicators only. A matching department does not
# establish that the complaint belongs to the corresponding finer category.
INDICATORS = [
    ("Academic", "Category", "Academic", "Existing broad label; may include assessment issues"),
    ("Assessment", None, None, "No dedicated category or reliable department-only indicator"),
    ("Registration", "Primary_Department", "Registrar", "Department proxy; not a registration label"),
    ("Fees", "Primary_Department", "Finance", "Department proxy; not all finance issues concern fees"),
    ("Facilities", "Primary_Department", "Maintenance", "Department proxy; narrower than facilities"),
    ("IT", "Primary_Department", "IT", "Department proxy; routing is not category ground truth"),
    ("Library", "Primary_Department", "Library", "Department proxy; routing is not category ground truth"),
    ("Student Services", "Primary_Department", "Student Welfare", "Department proxy; narrower than student services"),
]


def checksum(path):
    """Verify that the prepared development pool is unchanged."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalise(text):
    """Use the same normalisation as the established split procedure."""
    return " ".join(unicodedata.normalize("NFC", str(text)).casefold().split())


def analyse(frame):
    """Return aggregate counts without exporting complaint text or group IDs."""
    data = frame.copy()
    for column in COLUMNS:
        if column not in data.columns or data[column].isna().any() or data[column].str.strip().eq("").any():
            raise ValueError(f"Missing or empty field: {column}")
    if set(data["Category"]) != CATEGORIES or set(data["Primary_Department"]) != DEPARTMENTS:
        raise ValueError("Development label coverage differs from the recorded audit.")
    data["ComparisonText"] = data["Complaint_Description"].map(normalise)
    duplicateGroups = data.groupby("ComparisonText")
    conflicts = {column: int((duplicateGroups[column].nunique() > 1).sum())
                 for column in ("Category", "Complaint_Group_ID", "Primary_Department")}
    if conflicts["Category"] or conflicts["Complaint_Group_ID"]:
        raise ValueError("Repeated text has conflicting category or group assignments.")
    # Keep one example of each repeated text, following SplitDataset.py.
    # Department disagreements, if any, are separately reported as a limitation.
    unique = data.drop_duplicates("ComparisonText", keep="first").copy()
    grouped = unique.groupby(["Category", "Primary_Department"]).agg(
        Records=("Category", "size"), DistinctGroups=("Complaint_Group_ID", "nunique")
    ).reset_index()
    departments = unique.groupby("Primary_Department").agg(
        Records=("Category", "size"), DistinctGroups=("Complaint_Group_ID", "nunique"),
        DistinctBroadCategories=("Category", "nunique")
    ).reset_index()
    records = pd.crosstab(unique["Category"], unique["Primary_Department"])
    groups = unique.pivot_table(index="Category", columns="Primary_Department",
                                values="Complaint_Group_ID", aggfunc="nunique", fill_value=0)
    rows = []
    for target, field, value, note in INDICATORS:
        selected = unique.loc[unique[field].eq(value)] if field else None
        rows.append({"TargetCategory": target, "IndicatorField": field or "Not available",
                     "IndicatorValue": value or "Not available",
                     "IndicatorRecords": len(selected) if selected is not None else None,
                     "IndicatorGroups": int(selected["Complaint_Group_ID"].nunique()) if selected is not None else None,
                     "VerifiedEightClassLabels": False, "Interpretation": note})
    indicators = pd.DataFrame(rows).astype({"IndicatorRecords": "Int64", "IndicatorGroups": "Int64"})
    groupConflicts = int((unique.groupby("Complaint_Group_ID")["Primary_Department"].nunique() > 1).sum())
    summary = {"OriginalDevelopmentPoolRecords": len(data), "UniqueDevelopmentRecords": len(unique),
               "RepeatedTextsRemoved": len(data) - len(unique),
               "DistinctComplaintGroups": int(unique["Complaint_Group_ID"].nunique()),
               "DuplicateTextAnnotationConflicts": conflicts,
               "GroupsWithMultiplePrimaryDepartments": groupConflicts,
               "ExistingBroadCategories": sorted(CATEGORIES), "ExistingPrimaryDepartments": sorted(DEPARTMENTS),
               "TargetCategoryCount": len(INDICATORS), "VerifiedEightClassLabels": False,
               "Interpretation": "Exploratory annotation coverage only. Indicator counts can overlap and are not eight-class label counts.",
               "IndependentTestAccessed": False, "ExternalDataUsed": False,
               "LabelsModified": False, "TrainingPerformed": False}
    return summary, grouped, departments, records, groups, indicators


def main():
    """Run the diagnostic against the verified, prepared development pool."""
    if checksum(SOURCE) != EXPECTED:
        raise ValueError("Development pool checksum mismatch. Stop and investigate.")
    frame = pd.read_csv(SOURCE, dtype=str, keep_default_na=False)
    summary, grouped, departments, records, groups, indicators = analyse(frame)
    expectedCounts = (273, 268, 5, 153)
    actualCounts = tuple(summary[key] for key in ("OriginalDevelopmentPoolRecords", "UniqueDevelopmentRecords",
                                                 "RepeatedTextsRemoved", "DistinctComplaintGroups"))
    if actualCounts != expectedCounts or checksum(SOURCE) != EXPECTED:
        raise ValueError("Unexpected development pool counts or source modification.")
    summary["DevelopmentPoolSHA256"] = EXPECTED
    summary["SourceUnchanged"] = True
    OUTPUT.mkdir(parents=True, exist_ok=False)
    grouped.to_csv(OUTPUT / "CategoryDepartmentCounts.csv", index=False)
    departments.to_csv(OUTPUT / "DepartmentCoverage.csv", index=False)
    records.to_csv(OUTPUT / "CategoryDepartmentMatrix.csv")
    groups.to_csv(OUTPUT / "CategoryDepartmentGroupMatrix.csv")
    indicators.to_csv(OUTPUT / "TargetCategoryIndicators.csv", index=False)
    (OUTPUT / "CategoryFeasibilitySummary.json").write_text(json.dumps(summary, indent=4), encoding="utf-8")
    print("STUDENT COMPLAINT AI - CATEGORY FEASIBILITY")
    print(json.dumps(summary, indent=4))
    print("\nTARGET CATEGORY INDICATORS\n" + indicators.to_string(index=False))
    print("\nDepartment and category counts saved. No complaint text or group identifiers exported.")
    print("Independent test dataset not accessed. No training or relabelling performed.")


if __name__ == "__main__":
    main()
