"""
StudentComplaintAI - Complaint Category Agreement Analysis

Author: Mohammed Aly
Module: 6500CSQR - Final Year Project
Supervisor: Dr. Hafeez Ur Rehman

This diagnostic experiment compares the original dataset
categories with an AI-assisted blinded category review.

The analysis measures category agreement, identifies
potential classification ambiguity and investigates the
persistent Administrative classification weakness.

Only aggregate statistics are exported. Original complaint
labels, datasets and trained models remain unchanged.

The independent test dataset is not accessed.
"""

from pathlib import Path
import hashlib
import json
import math

import pandas as pd
import sklearn

from sklearn.metrics import cohen_kappa_score


# Establish project paths.
projectRoot = Path(__file__).resolve().parents[1]

reviewFolder = (
    projectRoot / "data" / "review" / "CategoryAudit"
)

outputFolder = (
    projectRoot / "results" / "categoryAgreement"
)

reviewPath = reviewFolder / "CategoryReview.xlsx"
keyPath = reviewFolder / "ReviewKey.csv"

categories = [
    "Academic",
    "Administrative",
    "Finance",
    "Infrastructure",
    "Technical"
]

reviewCategories = categories + ["Ambiguous"]

confidenceLevels = ["High", "Medium", "Low"]

expectedOriginalCounts = {
    "Administrative": 24,
    "Academic": 8,
    "Infrastructure": 8
}


def fileChecksum(filePath):
    """Record file integrity without exposing file content."""

    return hashlib.sha256(
        filePath.read_bytes()
    ).hexdigest()


def loadReview():
    """Load and validate the completed category review."""

    review = pd.read_excel(
        reviewPath,
        sheet_name="Category Review",
        dtype=str
    ).fillna("")

    requiredColumns = [
        "Review ID",
        "Complaint Description",
        "Review Category",
        "Confidence",
        "Review Notes"
    ]

    if not set(requiredColumns).issubset(review.columns):
        raise ValueError("Required review columns are missing.")

    if len(review) != 40:
        raise ValueError("Expected exactly 40 review records.")

    # Check that all required fields have been completed.
    for column in requiredColumns:

        review[column] = review[column].str.strip()

        if review[column].eq("").any():
            raise ValueError(
                f"Incomplete review field: {column}"
            )

    if review["Review ID"].duplicated().any():
        raise ValueError("Duplicate review identifiers.")

    if not review["Review Category"].isin(
        reviewCategories
    ).all():
        raise ValueError("Invalid review category detected.")

    if not review["Confidence"].isin(
        confidenceLevels
    ).all():
        raise ValueError("Invalid confidence level detected.")

    # Exclude complaint descriptions and review notes
    # from the agreement analysis.
    return review[
        ["Review ID", "Review Category", "Confidence"]
    ].copy()


def loadAnswerKey():
    """Load and verify the original category assignments."""

    key = pd.read_csv(
        keyPath,
        dtype=str
    ).fillna("")

    requiredColumns = [
        "ReviewID",
        "Category",
        "Complaint_Group_ID"
    ]

    if not set(requiredColumns).issubset(key.columns):
        raise ValueError("Required answer-key columns missing.")

    if len(key) != 40:
        raise ValueError("Unexpected answer-key record count.")

    for column in requiredColumns:

        key[column] = key[column].str.strip()

        if key[column].eq("").any():
            raise ValueError(
                f"Missing answer-key value: {column}"
            )

    if key["ReviewID"].duplicated().any():
        raise ValueError("Duplicate answer-key identifiers.")

    if not key["Category"].isin(categories).all():
        raise ValueError("Unexpected original category.")

    if key["Category"].value_counts().to_dict() != (
        expectedOriginalCounts
    ):
        raise ValueError("Original category distribution mismatch.")

    if key["Complaint_Group_ID"].nunique() != 24:
        raise ValueError("Unexpected complaint group count.")

    groupConsistency = key.groupby(
        "Complaint_Group_ID"
    )["Category"].nunique()

    if (groupConsistency > 1).any():
        raise ValueError("Conflicting original group labels.")

    return key.rename(columns={
        "ReviewID": "Review ID",
        "Category": "Original Category"
    })


def calculateKappa(data):
    """Calculate unweighted categorical agreement."""

    if data.empty:
        return None

    score = float(
        cohen_kappa_score(
            data["Original Category"],
            data["Review Category"]
        )
    )

    # Undefined statistics are represented as null in JSON.
    return score if math.isfinite(score) else None


def calculateAgreement(data):
    """Calculate overall agreement and ambiguity statistics."""

    total = len(data)

    matching = int(data["Agreement"].sum())

    ambiguous = int(
        data["Review Category"].eq("Ambiguous").sum()
    )

    nonAmbiguous = data.loc[
        data["Review Category"] != "Ambiguous"
    ]

    # Give each complaint group equal total influence.
    # Records belonging to larger groups receive less weight.
    groupSizes = data.groupby(
        "Complaint_Group_ID"
    )["Review ID"].transform("size")

    groupWeights = 1.0 / groupSizes

    groupWeightedAgreement = float(
        (data["Agreement"].astype(float) * groupWeights).sum()
        / groupWeights.sum()
    )

    return {
        "ReviewedRecords": total,
        "DistinctComplaintGroups": int(
            data["Complaint_Group_ID"].nunique()
        ),
        "MatchingRecords": matching,
        "NonMatchingRecords": total - matching,
        "NonAmbiguousDisagreements": (
            total - matching - ambiguous
        ),
        "AgreementPercent": matching / total * 100,
        "AmbiguousRecords": ambiguous,
        "AmbiguousPercent": ambiguous / total * 100,
        "NonAmbiguousRecords": len(nonAmbiguous),
        "NonAmbiguousAgreementPercent": (
            float(nonAmbiguous["Agreement"].mean() * 100)
            if not nonAmbiguous.empty else None
        ),
        "CohenKappaIncludingAmbiguous": calculateKappa(data),
        "CohenKappaExcludingAmbiguous": calculateKappa(
            nonAmbiguous
        ),
        "GroupWeightedAgreementPercent": (
            groupWeightedAgreement * 100
        )
    }


def analyseCategories(data):
    """Summarise agreement for each original category."""

    records = []

    for category in categories:

        subset = data.loc[
            data["Original Category"] == category
        ]

        if subset.empty:
            continue

        total = len(subset)

        matching = int(subset["Agreement"].sum())

        ambiguous = int(
            subset["Review Category"].eq("Ambiguous").sum()
        )

        records.append({
            "OriginalCategory": category,
            "ReviewedRecords": total,
            "DistinctGroups": int(
                subset["Complaint_Group_ID"].nunique()
            ),
            "MatchingRecords": matching,
            "NonMatchingRecords": total - matching,
            "AmbiguousRecords": ambiguous,
            "AgreementPercent": matching / total * 100
        })

    return pd.DataFrame(records)


def analyseConfidence(data):
    """Compare agreement across review confidence levels."""

    records = []

    for confidence in confidenceLevels:

        subset = data.loc[
            data["Confidence"] == confidence
        ]

        if subset.empty:
            continue

        records.append({
            "Confidence": confidence,
            "ReviewedRecords": len(subset),
            "MatchingRecords": int(
                subset["Agreement"].sum()
            ),
            "AgreementPercent": float(
                subset["Agreement"].mean() * 100
            )
        })

    return pd.DataFrame(records)


def main():
    """Execute the diagnostic category agreement analysis."""

    print("=" * 65)
    print("STUDENT COMPLAINT AI - CATEGORY AGREEMENT")
    print("=" * 65)

    if not reviewPath.is_file():
        raise FileNotFoundError("Category review workbook missing.")

    if not keyPath.is_file():
        raise FileNotFoundError("Original review answer key missing.")

    # Preserve previously completed research evidence.
    if outputFolder.exists():
        raise FileExistsError(
            "Agreement results already exist. "
            "Preserve them before repeating this analysis."
        )

    reviewChecksum = fileChecksum(reviewPath)
    keyChecksum = fileChecksum(keyPath)

    review = loadReview()
    key = loadAnswerKey()

    # Verify that both files contain identical review IDs.
    if set(review["Review ID"]) != set(key["Review ID"]):
        raise ValueError(
            "Review workbook and answer-key identifiers differ."
        )

    # Match records by identifier rather than spreadsheet order.
    combined = review.merge(
        key,
        on="Review ID",
        how="inner",
        validate="one_to_one"
    )

    if len(combined) != 40:
        raise ValueError("Incomplete record matching.")

    combined["Agreement"] = (
        combined["Original Category"]
        == combined["Review Category"]
    )

    overall = calculateAgreement(combined)

    categorySummary = analyseCategories(combined)

    confidenceSummary = analyseConfidence(combined)

    # Create an aggregate agreement matrix.
    # Rows represent original dataset categories.
    # Columns represent the proposed review categories.
    agreementMatrix = pd.crosstab(
        combined["Original Category"],
        combined["Review Category"]
    ).reindex(
        index=categories,
        columns=reviewCategories,
        fill_value=0
    )

    if int(agreementMatrix.to_numpy().sum()) != 40:
        raise ValueError("Agreement matrix count mismatch.")

    # Investigate where original Administrative complaints
    # were classified during the blinded review.
    administrative = combined.loc[
        combined["Original Category"] == "Administrative"
    ]

    administrativeDistribution = {
        category: int(
            administrative["Review Category"]
            .eq(category).sum()
        )
        for category in reviewCategories
    }

    summary = {
        "Experiment": "CategoryAgreement",
        "ReviewMethod": "AI-assisted blinded diagnostic review",
        "IndependentHumanAnnotationStudy": False,
        "SampleSelection": {
            "Administrative": 24,
            "Academic": 8,
            "Infrastructure": 8
        },
        **overall,
        "AdministrativeReviewDistribution": (
            administrativeDistribution
        ),
        "ConfidenceDistribution": {
            level: int(
                combined["Confidence"].eq(level).sum()
            )
            for level in confidenceLevels
        },
        "CategoryResults": categorySummary.to_dict(
            orient="records"
        ),
        "ReviewWorkbookChecksum": reviewChecksum,
        "ReviewKeyChecksum": keyChecksum,
        "ScikitLearnVersion": sklearn.__version__,
        "OriginalLabelsModified": False,
        "IndependentTestUsed": False,
        "Interpretation": (
            "Diagnostic agreement only. Disagreements do not "
            "establish that the original labels are incorrect."
        )
    }

    # Confirm that the input files remain unchanged.
    if fileChecksum(reviewPath) != reviewChecksum:
        raise RuntimeError("Review workbook changed during analysis.")

    if fileChecksum(keyPath) != keyChecksum:
        raise RuntimeError("Answer key changed during analysis.")

    outputFolder.mkdir(parents=True)

    # Save aggregate results without complaint descriptions
    # or individual review and complaint group identifiers.
    categorySummary.to_csv(
        outputFolder / "CategoryAgreement.csv",
        index=False
    )

    confidenceSummary.to_csv(
        outputFolder / "ConfidenceAgreement.csv",
        index=False
    )

    agreementMatrix.to_csv(
        outputFolder / "AgreementMatrix.csv",
        index_label="Original Category"
    )

    (
        outputFolder / "AgreementSummary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=4,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    print("\nOVERALL AGREEMENT")
    print("-" * 65)

    for name, value in overall.items():

        if isinstance(value, float):
            print(f"{name}: {value:.4f}")
        else:
            print(f"{name}: {value}")

    print("\nCATEGORY AGREEMENT")
    print(categorySummary.round(4).to_string(index=False))

    print("\nAGREEMENT MATRIX")
    print(agreementMatrix.to_string())

    print("\nADMINISTRATIVE CATEGORY REVIEW")

    for category, count in administrativeDistribution.items():
        print(f"{category}: {count}")

    print("\nCONFIDENCE AGREEMENT")
    print(confidenceSummary.round(4).to_string(index=False))

    print("\nOriginal dataset labels remain unchanged.")
    print("Independent test dataset was not accessed.")
    print("No individual complaint descriptions were exported.")
    print("Category agreement analysis completed successfully.")

    print("\nResults directory:")
    print(outputFolder)


# Execute the analysis when called directly as a module.
if __name__ == "__main__":
    main()
