"""
StudentComplaintAI - Group-Aware Cross-Validation Planning

Author: Mohammed Aly
Module: 6500CSQR - Final Year Project
Supervisor: Dr. Hafeez Ur Rehman

This script establishes and verifies a reproducible
three-fold cross-validation configuration.

The original training and validation datasets form
the development pool. Related complaint groups remain
separated between training and validation within each fold.

The independent test dataset is not accessed.
Existing datasets and trained models are not modified.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
import sklearn

from sklearn.model_selection import StratifiedGroupKFold

# Reuse the established dataset verification functions.
from training import TrainClassifier as baseline


# Locate the project and experimental output directory.
projectRoot = Path(__file__).resolve().parents[1]

outputFolder = (
    projectRoot / "results" / "crossValidation"
)

numberOfFolds = 3
randomSeed = 42

categoryColumn = "Category"
groupColumn = "Complaint_Group_ID"
textColumn = "Complaint_Description"


def loadDevelopmentPool(configuration):
    """Combine the verified training and validation splits."""

    train = baseline.loadDataset(
        "train.csv",
        configuration["Checksums"]["Training"],
        configuration["TrainingRecords"]
    )

    validation = baseline.loadDataset(
        "validation.csv",
        configuration["Checksums"]["Validation"],
        configuration["ValidationRecords"]
    )

    # Preserve both existing datasets without modification.
    development = pd.concat(
        [train, validation],
        ignore_index=True
    )

    requiredColumns = {
        categoryColumn,
        groupColumn,
        textColumn
    }

    if not requiredColumns.issubset(development.columns):
        raise ValueError("Required dataset columns are missing.")

    for column in requiredColumns:

        if development[column].isna().any():
            raise ValueError(f"Missing values in {column}.")

        if development[column].astype(str).str.strip().eq("").any():
            raise ValueError(f"Empty values in {column}.")

    if development[textColumn].duplicated().any():
        raise ValueError("Repeated complaint descriptions detected.")

    return development


def inspectFold(
    foldNumber,
    development,
    trainingIndices,
    validationIndices,
    categories
):
    """Verify group separation and category coverage."""

    foldTrain = development.iloc[trainingIndices]
    foldValidation = development.iloc[validationIndices]

    trainingGroups = set(foldTrain[groupColumn])
    validationGroups = set(foldValidation[groupColumn])

    overlappingGroups = (
        trainingGroups & validationGroups
    )

    overlappingTexts = (
        set(foldTrain[textColumn])
        & set(foldValidation[textColumn])
    )

    if overlappingGroups:
        raise ValueError(
            f"Complaint group leakage in fold {foldNumber}."
        )

    if overlappingTexts:
        raise ValueError(
            f"Complaint text leakage in fold {foldNumber}."
        )

    records = []

    # Confirm that every category is represented
    # in both portions of each experimental fold.
    for category in categories:

        trainingCategory = foldTrain.loc[
            foldTrain[categoryColumn] == category
        ]

        validationCategory = foldValidation.loc[
            foldValidation[categoryColumn] == category
        ]

        if trainingCategory.empty or validationCategory.empty:

            raise ValueError(
                f"Category {category} is missing from "
                f"training or validation in fold {foldNumber}."
            )

        records.append({
            "Fold": foldNumber,
            "Category": category,
            "TrainingRecords": len(trainingCategory),
            "ValidationRecords": len(validationCategory),
            "TrainingGroups": int(
                trainingCategory[groupColumn].nunique()
            ),
            "ValidationGroups": int(
                validationCategory[groupColumn].nunique()
            )
        })

    summary = {
        "Fold": foldNumber,
        "TrainingRecords": len(foldTrain),
        "ValidationRecords": len(foldValidation),
        "TrainingGroups": len(trainingGroups),
        "ValidationGroups": len(validationGroups),
        "GroupOverlap": len(overlappingGroups),
        "TextOverlap": len(overlappingTexts)
    }

    return summary, records


def main():
    """Establish the proposed cross-validation configuration."""

    print("=" * 60)
    print("STUDENT COMPLAINT AI - CROSS-VALIDATION PLANNING")
    print("=" * 60)

    configuration = baseline.loadConfiguration()

    development = loadDevelopmentPool(configuration)

    categories = sorted(
        configuration["LabelMapping"],
        key=configuration["LabelMapping"].get
    )

    if set(development[categoryColumn]) != set(categories):
        raise ValueError("Unexpected category labels.")

    # Verify that each complaint group belongs to one category.
    groupConsistency = development.groupby(
        groupColumn
    )[categoryColumn].nunique()

    if (groupConsistency > 1).any():
        raise ValueError("Conflicting complaint group labels.")

    print("\nDEVELOPMENT DATASET")

    print("Total records:", len(development))

    print(
        "Unique complaint groups:",
        development[groupColumn].nunique()
    )

    groupDistribution = development.groupby(
        categoryColumn
    )[groupColumn].nunique()

    print("\nUnique groups per category:")
    print(groupDistribution.to_string())

    if (groupDistribution < numberOfFolds).any():

        raise ValueError(
            "Insufficient complaint groups for the "
            "proposed number of folds."
        )

    splitter = StratifiedGroupKFold(
        n_splits=numberOfFolds,
        shuffle=True,
        random_state=randomSeed
    )

    foldSummaries = []
    categoryRecords = []

    # Track validation coverage to verify that every
    # development record is evaluated exactly once.
    validationCoverage = np.zeros(
        len(development),
        dtype=int
    )

    for foldNumber, indices in enumerate(
        splitter.split(
            development,
            development[categoryColumn],
            groups=development[groupColumn]
        ),
        start=1
    ):

        trainingIndices, validationIndices = indices

        validationCoverage[validationIndices] += 1

        summary, records = inspectFold(
            foldNumber,
            development,
            trainingIndices,
            validationIndices,
            categories
        )

        foldSummaries.append(summary)
        categoryRecords.extend(records)

    if not np.all(validationCoverage == 1):

        raise ValueError(
            "Incorrect cross-validation record coverage."
        )

    foldTable = pd.DataFrame(foldSummaries)

    categoryTable = pd.DataFrame(categoryRecords)

    # Export aggregate statistics only after all checks pass.
    outputFolder.mkdir(
        parents=True,
        exist_ok=True
    )

    foldTable.to_csv(
        outputFolder / "FoldSummary.csv",
        index=False
    )

    categoryTable.to_csv(
        outputFolder / "FoldCategoryDistribution.csv",
        index=False
    )

    experimentConfiguration = {
        "Method": "StratifiedGroupKFold",
        "NumberOfFolds": numberOfFolds,
        "RandomSeed": randomSeed,
        "Shuffle": True,
        "DevelopmentRecords": len(development),
        "DevelopmentGroups": int(
            development[groupColumn].nunique()
        ),
        "DevelopmentOrder": "Training followed by validation",
        "GroupColumn": groupColumn,
        "CategoryColumn": categoryColumn,
        "LabelMapping": configuration["LabelMapping"],
        "ScikitLearnVersion": sklearn.__version__,
        "SourceChecksums": {
            "Training": configuration["Checksums"]["Training"],
            "Validation": configuration["Checksums"]["Validation"]
        },
        "AllCategoriesRepresented": True,
        "EveryRecordValidatedOnce": True,
        "IndependentTestUsed": False,
        "FoldSummaries": foldSummaries
    }

    (
        outputFolder / "CrossValidationConfiguration.json"
    ).write_text(
        json.dumps(experimentConfiguration, indent=4),
        encoding="utf-8"
    )

    print("\nFOLD SUMMARY")
    print(foldTable.to_string(index=False))

    print("\nCATEGORY DISTRIBUTION PER FOLD")
    print(categoryTable.to_string(index=False))

    print("\nAll complaint groups remain separated.")
    print("Every development record is validated once.")
    print("All categories are represented in every fold.")
    print("Independent test dataset was not accessed.")
    print("No complaint descriptions were exported.")
    print("No existing datasets or models were modified.")

    print("\nCross-validation planning completed successfully.")

    print("\nResults directory:")
    print(outputFolder)


# Execute the planning procedure as a Python module.
if __name__ == "__main__":
    main()
