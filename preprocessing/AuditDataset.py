"""
StudentComplaintAI - Dataset Audit

Author: Mohammed Aly
Module: 6500CSQR - Final Year Project

This script examines the approved university complaint dataset
before preprocessing and model training. It checks data quality,
category distributions, duplicate records and potential data
leakage between the training and testing datasets.

The original dataset files are not modified.
"""

from pathlib import Path
import hashlib
import pandas as pd


# Locate the project and raw dataset directories.
projectRoot = Path(__file__).resolve().parents[1]
dataFolder = projectRoot / "data" / "raw"

# Define the files required for the initial experiments.
trainPath = dataFolder / "train.csv"
testPath = dataFolder / "test.csv"

# These columns are required for classification, prioritisation,
# departmental routing and complaint group verification.
requiredColumns = [
    "Complaint_Description",
    "Category",
    "Severity",
    "Primary_Department",
    "Complaint_Group_ID"
]


def loadDataset(filePath):
    """Load a CSV file and verify that its required columns exist."""

    if not filePath.is_file():
        raise FileNotFoundError(
            f"Dataset file not found: {filePath}\n"
            "Place the approved CSV file inside data/raw."
        )

    dataset = pd.read_csv(filePath)

    missingColumns = set(requiredColumns) - set(dataset.columns)

    if missingColumns:
        raise ValueError(
            f"Missing required columns: {sorted(missingColumns)}"
        )

    return dataset


def normaliseText(text):
    """Standardise text temporarily for duplicate detection."""

    return (
        text.fillna("")
        .astype(str)
        .str.lower()
        .str.split()
        .str.join(" ")
    )


def auditDataset(name, dataset):
    """Display aggregate information about dataset quality."""

    print(f"\n{name} Dataset")
    print("-" * 60)

    print("Total records:", len(dataset))
    print("Total columns:", len(dataset.columns))
    print("Duplicate rows:", dataset.duplicated().sum())

    # Missing values may affect the reliability of model training.
    print("\nMissing Values:")
    print(dataset.isna().sum().to_string())

    # Category frequencies help identify class imbalance.
    print("\nComplaint Category Distribution:")
    print(dataset["Category"].value_counts().to_string())

    # Severity labels will support the prioritisation component.
    print("\nComplaint Severity Distribution:")
    print(dataset["Severity"].value_counts().to_string())

    # Related paraphrased complaints must remain in the same split.
    print("\nUnique Complaint Groups:")
    print(dataset["Complaint_Group_ID"].nunique())

    # Count repeated complaint texts without displaying their contents.
    complaintText = normaliseText(dataset["Complaint_Description"])
    validText = complaintText[complaintText != ""]

    print("\nEmpty Complaint Texts:", (complaintText == "").sum())
    print("Unique Complaint Texts:", validText.nunique())
    print("Repeated Complaint Texts:", validText.duplicated().sum())


def checkDataLeakage(train, test):
    """Check whether related complaints occur in both datasets."""

    trainGroups = set(train["Complaint_Group_ID"].dropna())
    testGroups = set(test["Complaint_Group_ID"].dropna())

    # Group overlap could allow paraphrased complaints to appear
    # in both training and testing, producing misleading results.
    overlappingGroups = trainGroups & testGroups

    trainText = set(
        normaliseText(train["Complaint_Description"])
    ) - {""}

    testText = set(
        normaliseText(test["Complaint_Description"])
    ) - {""}

    overlappingText = trainText & testText

    print("\nDATA LEAKAGE VERIFICATION")
    print("-" * 60)

    print("Overlapping Complaint Groups:", len(overlappingGroups))
    print("Overlapping Complaint Texts:", len(overlappingText))

    if overlappingGroups or overlappingText:
        print("Warning: Potential data leakage detected.")
    else:
        print("No exact text or complaint group overlap detected.")


def calculateChecksum(filePath):
    """Generate a SHA-256 checksum to document the file version."""

    return hashlib.sha256(filePath.read_bytes()).hexdigest()


def main():
    """Run the complete dataset quality audit."""

    print("=" * 60)
    print("STUDENT COMPLAINT AI - DATASET AUDIT")
    print("=" * 60)

    try:
        # Load the original published training and testing splits.
        train = loadDataset(trainPath)
        test = loadDataset(testPath)

        auditDataset("Training", train)
        auditDataset("Testing", test)

        checkDataLeakage(train, test)

        # File checksums support reproducibility and integrity checks.
        print("\nDATASET INTEGRITY")
        print("-" * 60)

        print("train.csv:", calculateChecksum(trainPath))
        print("test.csv:", calculateChecksum(testPath))

        combined = pd.concat([train, test], ignore_index=True)

        print("\nDATASET SUMMARY")
        print("-" * 60)

        print("Total Records:", len(combined))
        print("Training Records:", len(train))
        print("Testing Records:", len(test))
        print("Total Categories:", combined["Category"].nunique())
        print("Total Severity Levels:", combined["Severity"].nunique())
        print("Total Complaint Groups:",
              combined["Complaint_Group_ID"].nunique())

        print("\nDataset audit completed successfully.")
        print("=" * 60)

    except (OSError, ValueError, pd.errors.ParserError) as error:
        print(f"\nDataset Audit Error: {error}")
        raise SystemExit(1)


# Run the audit only when this script is executed directly.
if __name__ == "__main__":
    main()
