"""
StudentComplaintAI - Dataset Preparation

Author: Mohammed Aly
Module: 6500CSQR - Final Year Project
Supervisor: Dr. Hafeez Ur Rehman

This script prepares the approved university complaint dataset
for transformer-based text classification experiments.

The preparation process applies the confirmed privacy review,
removes unnecessary demographic attributes, standardises text
and verifies that training and testing records remain separate.

Original dataset files are preserved without modification.
"""

from pathlib import Path
import argparse
import unicodedata
import pandas as pd


# Define the project directories and required input files.
projectRoot = Path(__file__).resolve().parents[1]

rawFolder = projectRoot / "data" / "raw"
reviewFolder = projectRoot / "data" / "review"
processedFolder = projectRoot / "data" / "processed"
resultsFolder = projectRoot / "results"

reviewPath = reviewFolder / "PrivacyReview.xlsx"


# Retain only attributes relevant to the research objectives.
# Complaint group identifiers are retained for data separation,
# but will not be used as inputs to the classification models.
selectedColumns = [
    "Complaint_Description",
    "Category",
    "Severity",
    "Responsible_Departments",
    "Primary_Department",
    "Aspects",
    "Complaint_Group_ID"
]


# Use the original five categories for the initial experiments.
# The final application will later support eight categories.
allowedCategories = {
    "Academic",
    "Administrative",
    "Finance",
    "Infrastructure",
    "Technical"
}

allowedSeverity = {
    "Low",
    "Medium",
    "High",
    "Urgent"
}

allowedDecisions = {
    "KEEP",
    "REDACT",
    "EXCLUDE"
}


def cleanText(text):
    """Standardise Unicode and unnecessary whitespace."""

    text = unicodedata.normalize("NFC", str(text))

    return " ".join(text.split()).strip()


def comparisonText(text):
    """Create a temporary normalised value for duplicate checks."""

    return cleanText(text).casefold()


def loadDataset(filename, splitName):
    """Load an original dataset and validate its structure."""

    filePath = rawFolder / filename

    if not filePath.is_file():
        raise FileNotFoundError(
            f"Required dataset not found: {filename}"
        )

    dataset = pd.read_csv(
        filePath,
        dtype=str,
        keep_default_na=False
    )

    requiredColumns = set(selectedColumns) | {"ID"}

    missingColumns = requiredColumns - set(dataset.columns)

    if missingColumns:
        raise ValueError(
            f"{filename} is missing columns: "
            f"{sorted(missingColumns)}"
        )

    dataset["ID"] = dataset["ID"].str.strip()

    if dataset["ID"].eq("").any():
        raise ValueError(f"Empty record identifiers in {filename}")

    if dataset["ID"].duplicated().any():
        raise ValueError(
            f"Duplicate record identifiers in {filename}"
        )

    dataset["Dataset Split"] = splitName

    return dataset


def loadPrivacyReview():
    """Load and validate the confirmed privacy review workbook."""

    if not reviewPath.is_file():
        raise FileNotFoundError(
            "PrivacyReview.xlsx was not found in data/review."
        )

    review = pd.read_excel(
        reviewPath,
        sheet_name=0,
        dtype=str,
        keep_default_na=False
    )

    requiredColumns = {
        "Dataset Split",
        "Record ID",
        "Original Complaint",
        "Review Decision",
        "Redacted Complaint"
    }

    missingColumns = requiredColumns - set(review.columns)

    if missingColumns:
        raise ValueError(
            f"Missing privacy review columns: "
            f"{sorted(missingColumns)}"
        )

    review["Dataset Split"] = (
        review["Dataset Split"].str.strip()
    )

    review["Record ID"] = (
        review["Record ID"].str.strip()
    )

    review["Review Decision"] = (
        review["Review Decision"].str.strip().str.upper()
    )

    # Reject incomplete or invalid privacy decisions.
    invalidDecisions = ~review["Review Decision"].isin(
        allowedDecisions
    )

    if invalidDecisions.any():
        raise ValueError(
            f"{invalidDecisions.sum()} incomplete or invalid "
            "privacy decisions were found."
        )

    # Every original record must have exactly one review decision.
    duplicateReviews = review.duplicated(
        subset=["Dataset Split", "Record ID"]
    )

    if duplicateReviews.any():
        raise ValueError(
            "Duplicate record identifiers found in privacy review."
        )

    return review


def applyPrivacyReview(dataset, review):
    """Match each complaint with its corresponding review decision."""

    review = review.rename(columns={"Record ID": "ID"})

    reviewColumns = [
        "Dataset Split",
        "ID",
        "Original Complaint",
        "Review Decision",
        "Redacted Complaint"
    ]

    # Match records using both the split name and record ID.
    # This avoids incorrect matches if identifiers are reused.
    merged = dataset.merge(
        review[reviewColumns],
        on=["Dataset Split", "ID"],
        how="outer",
        validate="one_to_one",
        indicator=True
    )

    if not merged["_merge"].eq("both").all():
        raise ValueError(
            "The privacy workbook does not match the original "
            "dataset records."
        )

    # Confirm that the review was performed on the correct text.
    originalText = merged["Complaint_Description"].map(cleanText)

    reviewedText = merged["Original Complaint"].map(cleanText)

    if not originalText.eq(reviewedText).all():
        raise ValueError(
            "Original complaint text differs from the privacy "
            "review workbook."
        )

    decisionCounts = (
        merged["Review Decision"].value_counts().to_dict()
    )

    # Remove complaints marked for exclusion.
    prepared = merged.loc[
        merged["Review Decision"] != "EXCLUDE"
    ].copy()

    redactionMask = prepared["Review Decision"].eq("REDACT")

    redactedText = prepared.loc[
        redactionMask,
        "Redacted Complaint"
    ].map(cleanText)

    # A redaction decision must include replacement text.
    if redactedText.eq("").any():
        raise ValueError(
            "One or more redacted complaints have no replacement text."
        )

    prepared.loc[
        redactionMask,
        "Complaint_Description"
    ] = redactedText

    # Preserve natural language, punctuation and sentence meaning.
    # Transformer tokenisers handle further text representation.
    prepared["Complaint_Description"] = (
        prepared["Complaint_Description"].map(cleanText)
    )

    return prepared, decisionCounts


def validatePreparedDataset(dataset, splitName):
    """Check prepared records and target labels before saving."""

    if dataset.empty:
        raise ValueError(f"{splitName} dataset is empty.")

    for column in selectedColumns:

        dataset[column] = dataset[column].str.strip()

        if dataset[column].eq("").any():
            raise ValueError(
                f"{splitName}: Empty values found in {column}"
            )

    invalidCategories = (
        set(dataset["Category"]) - allowedCategories
    )

    if invalidCategories:
        raise ValueError(
            f"{splitName}: Unexpected complaint categories."
        )

    invalidSeverity = (
        set(dataset["Severity"]) - allowedSeverity
    )

    if invalidSeverity:
        raise ValueError(
            f"{splitName}: Unexpected severity labels."
        )

    if set(dataset["Category"]) != allowedCategories:
        raise ValueError(
            f"{splitName}: Not all five categories are represented."
        )


def verifyDataSeparation(train, test):
    """Prevent complaint groups and texts crossing dataset splits."""

    trainGroups = set(train["Complaint_Group_ID"])
    testGroups = set(test["Complaint_Group_ID"])

    groupOverlap = trainGroups & testGroups

    trainText = set(
        train["Complaint_Description"].map(comparisonText)
    )

    testText = set(
        test["Complaint_Description"].map(comparisonText)
    )

    textOverlap = trainText & testText

    # Privacy redaction may make previously different texts equal.
    # Therefore, separation is checked again after preprocessing.
    if groupOverlap or textOverlap:
        raise ValueError(
            "Potential data leakage after preprocessing. "
            f"Group overlap: {len(groupOverlap)}. "
            f"Text overlap: {len(textOverlap)}."
        )

    return len(groupOverlap), len(textOverlap)


def main():
    """Execute the complete dataset preparation pipeline."""

    parser = argparse.ArgumentParser(
        description="Prepare the privacy-screened complaint dataset."
    )

    parser.add_argument(
        "--confirm-review",
        action="store_true",
        help="Confirm acceptance of the privacy review decisions."
    )

    arguments = parser.parse_args()

    if not arguments.confirm_review:
        parser.error(
            "Confirm the privacy review before preprocessing "
            "by using --confirm-review."
        )

    print("=" * 60)
    print("STUDENT COMPLAINT AI - DATASET PREPARATION")
    print("=" * 60)

    try:

        train = loadDataset("train.csv", "Training")
        test = loadDataset("test.csv", "Testing")

        combined = pd.concat(
            [train, test],
            ignore_index=True
        )

        review = loadPrivacyReview()

        prepared, decisions = applyPrivacyReview(
            combined,
            review
        )

        # Preserve the publisher's original training and test split.
        preparedTrain = prepared.loc[
            prepared["Dataset Split"] == "Training",
            selectedColumns
        ].copy()

        preparedTest = prepared.loc[
            prepared["Dataset Split"] == "Testing",
            selectedColumns
        ].copy()

        validatePreparedDataset(preparedTrain, "Training")
        validatePreparedDataset(preparedTest, "Testing")

        groupOverlap, textOverlap = verifyDataSeparation(
            preparedTrain,
            preparedTest
        )

        # Record repeated texts without automatically deleting them.
        # Related records will be considered during validation splitting.
        trainDuplicates = (
            preparedTrain["Complaint_Description"]
            .map(comparisonText)
            .duplicated()
            .sum()
        )

        testDuplicates = (
            preparedTest["Complaint_Description"]
            .map(comparisonText)
            .duplicated()
            .sum()
        )

        # Create output folders only after successful validation.
        processedFolder.mkdir(parents=True, exist_ok=True)
        resultsFolder.mkdir(parents=True, exist_ok=True)

        # Save privacy-screened data locally.
        # Neither output file contains demographic attributes.
        preparedTrain.to_csv(
            processedFolder / "trainPool.csv",
            index=False,
            encoding="utf-8"
        )

        preparedTest.to_csv(
            processedFolder / "test.csv",
            index=False,
            encoding="utf-8"
        )

        # Save aggregate results without exposing complaint text.
        summary = [
            "STUDENT COMPLAINT AI - PREPROCESSING SUMMARY",
            "=" * 60,
            f"Original records: {len(combined)}",
            f"Retained records: {decisions.get('KEEP', 0)}",
            f"Redacted records: {decisions.get('REDACT', 0)}",
            f"Excluded records: {decisions.get('EXCLUDE', 0)}",
            f"Prepared training pool: {len(preparedTrain)}",
            f"Prepared test records: {len(preparedTest)}",
            f"Total prepared records: {len(prepared)}",
            f"Retained columns: {len(selectedColumns)}",
            f"Overlapping complaint groups: {groupOverlap}",
            f"Overlapping complaint texts: {textOverlap}",
            f"Repeated training texts: {trainDuplicates}",
            f"Repeated testing texts: {testDuplicates}",
            "",
            "Removed unnecessary attributes:",
            "ID, Timestamp, Gender, Semester, Student_Dept",
            "",
            "Privacy review: AI-assisted and student-confirmed.",
            "Original dataset files remain unchanged.",
            "Independent test set remains separate.",
            "",
            "Dataset preparation completed successfully."
        ]

        summaryText = "\n".join(summary)

        summaryPath = resultsFolder / "PreprocessingSummary.txt"

        summaryPath.write_text(
            summaryText,
            encoding="utf-8"
        )

        print()
        print(summaryText)
        print("=" * 60)

    except (OSError, ValueError, pd.errors.ParserError) as error:

        print(f"\nDataset Preparation Error: {error}")

        raise SystemExit(1)


# Execute the pipeline only when the script is run directly.
if __name__ == "__main__":
    main()
