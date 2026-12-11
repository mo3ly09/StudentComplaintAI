"""
StudentComplaintAI - Training Category Diversity Analysis

Author: Mohammed Aly
Module: 6500CSQR - Final Year Project
Supervisor: Dr. Hafeez Ur Rehman

This script investigates category imbalance at both
record and complaint-group levels.

Only the verified training dataset is analysed.
No complaint descriptions or individual identifiers
are exported.
"""

from pathlib import Path

from training import TrainClassifier as baseline


# Locate the project and research output directory.
projectRoot = Path(__file__).resolve().parents[1]

outputFolder = (
    projectRoot / "results" / "categoryDiversity"
)


def main():
    """Analyse and document training category diversity."""

    configuration = baseline.loadConfiguration()

    # Load the training split and verify its integrity.
    train = baseline.loadDataset(
        "train.csv",
        configuration["Checksums"]["Training"],
        configuration["TrainingRecords"]
    )

    groupColumn = "Complaint_Group_ID"

    if groupColumn not in train.columns:
        raise ValueError("Complaint group column is missing.")

    if train[groupColumn].isna().any():
        raise ValueError("Missing complaint group identifiers.")

    if train[groupColumn].astype(str).str.strip().eq("").any():
        raise ValueError("Empty complaint group identifiers.")

    # Compare the number of records and distinct groups
    # represented within each complaint category.
    summary = train.groupby("Category").agg(
        Records=("Category", "size"),
        UniqueGroups=(groupColumn, "nunique")
    )

    summary["RecordsPerGroup"] = (
        summary["Records"] / summary["UniqueGroups"]
    )

    # Check whether individual complaint groups contain
    # inconsistent category assignments.
    categoryCounts = train.groupby(
        groupColumn
    )["Category"].nunique()

    conflictingGroups = int(
        (categoryCounts > 1).sum()
    )

    recordRatio = (
        summary["Records"].max()
        / summary["Records"].min()
    )

    groupRatio = (
        summary["UniqueGroups"].max()
        / summary["UniqueGroups"].min()
    )

    # Save aggregate findings without exporting raw text.
    outputFolder.mkdir(
        parents=True,
        exist_ok=True
    )

    summary.to_csv(
        outputFolder / "CategoryDiversity.csv",
        index_label="Category"
    )

    report = "\n".join([
        "STUDENT COMPLAINT AI - CATEGORY DIVERSITY",
        "=" * 60,
        "",
        summary.round(4).to_string(),
        "",
        f"Training records: {len(train)}",
        f"Unique complaint groups: "
        f"{train[groupColumn].nunique()}",
        f"Groups with conflicting categories: "
        f"{conflictingGroups}",
        f"Record imbalance ratio: {recordRatio:.2f}:1",
        f"Group imbalance ratio: {groupRatio:.2f}:1",
        "",
        "Only the training dataset was analysed.",
        "No individual complaint descriptions were exported.",
        "The independent test dataset was not accessed.",
        "No datasets or models were modified."
    ])

    (
        outputFolder / "DiversitySummary.txt"
    ).write_text(
        report,
        encoding="utf-8"
    )

    print(report)

    print("\nResults directory:")
    print(outputFolder)


# Run the analysis when executed as a module.
if __name__ == "__main__":
    main()
