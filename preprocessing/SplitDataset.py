"""
StudentComplaintAI - Experimental Dataset Splitting

Author: Mohammed Aly
Module: 6500CSQR - Final Year Project
Supervisor: Dr. Hafeez Ur Rehman

This script prepares reproducible training and validation
datasets for the initial transformer classification experiments.

Repeated complaint texts are checked before removal.
Related complaints remain within the same dataset split
to reduce the risk of data leakage.

The independent testing dataset and original prepared
training pool are preserved without modification.
"""

from pathlib import Path
import hashlib
import json
import unicodedata

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


# Locate project files independently of the working directory.
projectRoot = Path(__file__).resolve().parents[1]
processedFolder = projectRoot / "data" / "processed"
resultsFolder = projectRoot / "results"

poolPath = processedFolder / "trainPool.csv"
testPath = processedFolder / "test.csv"

# A fixed seed allows the same split to be reproduced.
randomSeed = 42
validationTarget = 0.20
numberOfFolds = 5

# Use a consistent label order for all three models.
categories = [
    "Academic",
    "Administrative",
    "Finance",
    "Infrastructure",
    "Technical"
]

# Only retain information required for category classification.
# Group identifiers support splitting but are not model inputs.
classificationColumns = [
    "Complaint_Description",
    "Category",
    "Complaint_Group_ID"
]


def normaliseText(text):
    """Create a consistent text value for duplicate comparisons."""

    text = unicodedata.normalize("NFC", str(text))

    return " ".join(text.casefold().split())


def loadDataset(filePath, requiredColumns):
    """Load a prepared CSV file and validate its required fields."""

    if not filePath.is_file():
        raise FileNotFoundError(
            f"Required dataset not found: {filePath.name}"
        )

    dataset = pd.read_csv(
        filePath,
        dtype=str,
        keep_default_na=False
    )

    missingColumns = set(requiredColumns) - set(dataset.columns)

    if missingColumns:
        raise ValueError(
            f"Missing columns: {sorted(missingColumns)}"
        )

    if dataset.empty:
        raise ValueError(
            f"{filePath.name} contains no records."
        )

    for column in requiredColumns:

        if dataset[column].str.strip().eq("").any():
            raise ValueError(
                f"Empty values detected in {column}."
            )

    return dataset


def removeRepeatedTexts(dataset):
    """Remove redundant text occurrences after checking consistency."""

    prepared = dataset.copy()

    prepared["ComparisonText"] = (
        prepared["Complaint_Description"].map(normaliseText)
    )

    # Identical texts must not have conflicting category labels
    # or belong to different complaint groups.
    textGroups = prepared.groupby("ComparisonText")

    categoryConflicts = (
        textGroups["Category"].nunique() > 1
    ).sum()

    groupConflicts = (
        textGroups["Complaint_Group_ID"].nunique() > 1
    ).sum()

    if categoryConflicts or groupConflicts:
        raise ValueError(
            "Conflicting duplicate records require investigation."
        )

    originalCount = len(prepared)

    # Retain one occurrence of each normalised complaint text.
    prepared = prepared.drop_duplicates(
        subset=["ComparisonText"],
        keep="first"
    ).reset_index(drop=True)

    removedCount = originalCount - len(prepared)

    # The original training pool remains available for future
    # severity and departmental routing experiments.
    return prepared, removedCount


def categoryProportions(dataset):
    """Calculate category proportions using a fixed label order."""

    return (
        dataset["Category"]
        .value_counts(normalize=True)
        .reindex(categories, fill_value=0)
    )


def createValidationSplit(dataset):
    """Select a reproducible and approximately balanced group split."""

    if set(dataset["Category"]) != set(categories):
        raise ValueError(
            "The training pool must contain all five categories."
        )

    splitter = StratifiedGroupKFold(
        n_splits=numberOfFolds,
        shuffle=True,
        random_state=randomSeed
    )

    originalProportions = categoryProportions(dataset)

    bestScore = float("inf")
    selectedSplit = None

    # Evaluate candidate folds using only their size and
    # category distribution, not model performance.
    for foldNumber, (trainIndices, validationIndices) in enumerate(
        splitter.split(
            dataset,
            dataset["Category"],
            groups=dataset["Complaint_Group_ID"]
        ),
        start=1
    ):

        train = dataset.iloc[trainIndices].copy()
        validation = dataset.iloc[validationIndices].copy()

        # Every category must be represented in both splits.
        if set(train["Category"]) != set(categories):
            continue

        if set(validation["Category"]) != set(categories):
            continue

        validationFraction = len(validation) / len(dataset)

        sizeDifference = abs(
            validationFraction - validationTarget
        )

        distributionDifference = (
            categoryProportions(validation)
            - originalProportions
        ).abs().mean()

        # Prefer a fold close to the target size with a
        # representative distribution of complaint categories.
        score = sizeDifference + distributionDifference

        if score < bestScore:

            bestScore = score

            selectedSplit = (
                train,
                validation,
                foldNumber
            )

    if selectedSplit is None:
        raise ValueError(
            "No valid group-aware split could be created."
        )

    return selectedSplit


def verifySeparation(train, validation, test):
    """Check group and exact-text separation between all datasets."""

    datasets = {
        "Training": train,
        "Validation": validation,
        "Testing": test
    }

    comparisons = [
        ("Training", "Validation"),
        ("Training", "Testing"),
        ("Validation", "Testing")
    ]

    results = []

    for firstName, secondName in comparisons:

        first = datasets[firstName]
        second = datasets[secondName]

        firstGroups = set(first["Complaint_Group_ID"])
        secondGroups = set(second["Complaint_Group_ID"])

        firstTexts = set(
            first["Complaint_Description"].map(normaliseText)
        )

        secondTexts = set(
            second["Complaint_Description"].map(normaliseText)
        )

        groupOverlap = len(firstGroups & secondGroups)
        textOverlap = len(firstTexts & secondTexts)

        results.append({
            "Comparison": f"{firstName} vs {secondName}",
            "GroupOverlap": groupOverlap,
            "TextOverlap": textOverlap
        })

        # Stop immediately if any split contains overlapping data.
        if groupOverlap or textOverlap:
            raise ValueError(
                f"Data leakage detected between "
                f"{firstName} and {secondName}."
            )

    return results


def calculateChecksum(filePath):
    """Generate a SHA-256 checksum for experiment reproducibility."""

    return hashlib.sha256(filePath.read_bytes()).hexdigest()


def main():
    """Execute the complete experimental splitting pipeline."""

    print("=" * 60)
    print("STUDENT COMPLAINT AI - DATASET SPLITTING")
    print("=" * 60)

    try:

        pool = loadDataset(
            poolPath,
            classificationColumns
        )

        # Only the text and group identifiers of the test set
        # are loaded for the leakage check.
        test = loadDataset(
            testPath,
            [
                "Complaint_Description",
                "Complaint_Group_ID"
            ]
        )[[
            "Complaint_Description",
            "Complaint_Group_ID"
        ]]

        originalTestChecksum = calculateChecksum(testPath)

        uniquePool, removedCount = removeRepeatedTexts(pool)

        train, validation, selectedFold = (
            createValidationSplit(uniquePool)
        )

        leakageResults = verifySeparation(
            train,
            validation,
            test
        )

        # Ensure all unique training-pool records are accounted for.
        if len(train) + len(validation) != len(uniquePool):
            raise ValueError(
                "The generated split has an unexpected record count."
            )

        # Save only classification-related columns.
        train = train[classificationColumns].copy()
        validation = validation[classificationColumns].copy()

        trainPath = processedFolder / "train.csv"
        validationPath = processedFolder / "validation.csv"

        train.to_csv(
            trainPath,
            index=False,
            encoding="utf-8"
        )

        validation.to_csv(
            validationPath,
            index=False,
            encoding="utf-8"
        )

        # Confirm that the independent test file was not changed.
        if calculateChecksum(testPath) != originalTestChecksum:
            raise ValueError(
                "The independent test dataset was modified."
            )

        resultsFolder.mkdir(
            parents=True,
            exist_ok=True
        )

        distribution = pd.DataFrame({
            "Training": train["Category"].value_counts(),
            "Validation": validation["Category"].value_counts()
        }).reindex(categories, fill_value=0).fillna(0).astype(int)

        distribution.to_csv(
            resultsFolder / "SplitDistribution.csv",
            index_label="Category"
        )

        # Store the same category-to-number mapping for all models.
        labelMapping = {
            category: index
            for index, category in enumerate(categories)
        }

        configuration = {
            "RandomSeed": randomSeed,
            "NumberOfFolds": numberOfFolds,
            "SelectedFold": selectedFold,
            "TargetValidationFraction": validationTarget,
            "ActualValidationFraction": (
                len(validation) / len(uniquePool)
            ),
            "OriginalTrainingPool": len(pool),
            "RemovedRepeatedTexts": removedCount,
            "TrainingRecords": len(train),
            "ValidationRecords": len(validation),
            "TestingRecords": len(test),
            "LabelMapping": labelMapping,
            "Checksums": {
                "TrainingPool": calculateChecksum(poolPath),
                "Training": calculateChecksum(trainPath),
                "Validation": calculateChecksum(validationPath),
                "Testing": originalTestChecksum
            },
            "LeakageChecks": leakageResults
        }

        # Save aggregate configuration and checksums only.
        # No individual complaint descriptions are exported.
        configurationPath = (
            resultsFolder / "SplitConfiguration.json"
        )

        configurationPath.write_text(
            json.dumps(configuration, indent=4),
            encoding="utf-8"
        )

        summary = [
            "STUDENT COMPLAINT AI - DATASET SPLIT SUMMARY",
            "=" * 60,
            f"Original training pool: {len(pool)}",
            f"Repeated texts removed: {removedCount}",
            f"Unique training pool: {len(uniquePool)}",
            f"Final training records: {len(train)}",
            f"Final validation records: {len(validation)}",
            f"Independent test records: {len(test)}",
            f"Random seed: {randomSeed}",
            f"Selected fold: {selectedFold}",
            "",
            "COMPLAINT GROUP DISTRIBUTION",
            "-" * 60,
            f"Training groups: {train['Complaint_Group_ID'].nunique()}",
            f"Validation groups: {validation['Complaint_Group_ID'].nunique()}",
            f"Testing groups: {test['Complaint_Group_ID'].nunique()}",
            "",
            "CATEGORY DISTRIBUTION",
            "-" * 60,
            distribution.to_string(),
            "",
            "DATA LEAKAGE VERIFICATION",
            "-" * 60
        ]

        for result in leakageResults:

            summary.append(
                f"{result['Comparison']}: "
                f"Group overlap = {result['GroupOverlap']}, "
                f"Text overlap = {result['TextOverlap']}"
            )

        summary.extend([
            "",
            "All five categories are represented in both splits.",
            "Original training pool remains unchanged.",
            "Independent test dataset remains unchanged.",
            "Dataset splitting completed successfully."
        ])

        summaryText = "\n".join(summary)

        summaryPath = resultsFolder / "SplitSummary.txt"

        summaryPath.write_text(
            summaryText,
            encoding="utf-8"
        )

        print()
        print(summaryText)
        print("=" * 60)

    except (OSError, ValueError, pd.errors.ParserError) as error:

        print(f"\nDataset Splitting Error: {error}")
        raise SystemExit(1)


# Execute the script only when called directly.
if __name__ == "__main__":
    main()
