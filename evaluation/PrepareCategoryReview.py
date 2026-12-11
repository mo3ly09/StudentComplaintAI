"""
StudentComplaintAI - Category Quality Investigation

Author: Mohammed Aly
Module: 6500CSQR - Final Year Project
Supervisor: Dr. Hafeez Ur Rehman

Prepares a blinded review of complaint categories to
investigate the persistent Administrative classification
weakness observed during transformer experiments.

Only the development dataset is used. Original category
labels are stored separately from the review workbook.

No original datasets or trained models are modified.
The independent test dataset remains reserved.
"""

from pathlib import Path

import pandas as pd

from openpyxl.styles import (
    Font,
    PatternFill,
    Alignment
)

from openpyxl.worksheet.datavalidation import DataValidation

# Reuse the verified development dataset loading functions.
from training import TrainClassifier as baseline

from evaluation import PlanCrossValidation as planner


# Establish project paths and reproducible review settings.
projectRoot = Path(__file__).resolve().parents[1]

outputFolder = (
    projectRoot / "data" / "review" / "CategoryAudit"
)

randomSeed = 42

categoryColumn = "Category"
groupColumn = "Complaint_Group_ID"
textColumn = "Complaint_Description"


def selectComparisonRecords(development, category):
    """Select examples from distinct complaint groups."""

    selected = development.loc[
        development[categoryColumn] == category
    ]

    # Select one complaint from each available group.
    representatives = selected.groupby(
        groupColumn,
        group_keys=False
    ).sample(
        n=1,
        random_state=randomSeed
    )

    if len(representatives) < 8:
        raise ValueError(
            f"Insufficient complaint groups for {category}."
        )

    # Select eight distinct group representatives.
    return representatives.sample(
        n=8,
        random_state=randomSeed
    )


def prepareReview(development):
    """Construct a reproducible blinded review sample."""

    administrative = development.loc[
        development[categoryColumn] == "Administrative"
    ]

    academic = selectComparisonRecords(
        development,
        "Academic"
    )

    infrastructure = selectComparisonRecords(
        development,
        "Infrastructure"
    )

    if len(administrative) != 24:
        raise ValueError(
            "Unexpected Administrative record count."
        )

    # Randomise the ordering to hide category membership.
    selected = pd.concat(
        [administrative, academic, infrastructure],
        ignore_index=True
    ).sample(
        frac=1,
        random_state=randomSeed
    ).reset_index(drop=True)

    selected["ReviewID"] = [
        f"CR{number:03d}"
        for number in range(1, len(selected) + 1)
    ]

    # Original labels are excluded from the review workbook.
    review = pd.DataFrame({
        "Review ID": selected["ReviewID"],
        "Complaint Description": selected[textColumn],
        "Review Category": "",
        "Confidence": "",
        "Review Notes": ""
    })

    # The answer key remains private and separate.
    answerKey = selected[
        ["ReviewID", categoryColumn, groupColumn]
    ].copy()

    return review, answerKey


def saveWorkbook(review):
    """Create a readable local category-review workbook."""

    workbookPath = outputFolder / "CategoryReview.xlsx"

    with pd.ExcelWriter(
        workbookPath,
        engine="openpyxl"
    ) as writer:

        review.to_excel(
            writer,
            sheet_name="Category Review",
            index=False
        )

        sheet = writer.sheets["Category Review"]

        sheet.freeze_panes = "C2"
        sheet.auto_filter.ref = sheet.dimensions

        # Format the header for clear visual separation.
        for cell in sheet[1]:

            cell.fill = PatternFill(
                fill_type="solid",
                fgColor="26384A"
            )

            cell.font = Font(
                bold=True,
                color="FFFFFF"
            )

            cell.alignment = Alignment(
                horizontal="center",
                vertical="center"
            )

        widths = {
            "A": 16,
            "B": 90,
            "C": 24,
            "D": 18,
            "E": 65
        }

        for column, width in widths.items():
            sheet.column_dimensions[column].width = width

        for row in sheet.iter_rows(min_row=2):

            for cell in row:
                cell.alignment = Alignment(
                    vertical="top",
                    wrap_text=True
                )

            # Preserve complaint descriptions as literal text.
            # This prevents spreadsheet formula interpretation.
            row[1].data_type = "s"

            sheet.row_dimensions[row[0].row].height = 65

        # Restrict review decisions to documented categories.
        categoryValidation = DataValidation(
            type="list",
            formula1=(
                '"Academic,Administrative,Finance,'
                'Infrastructure,Technical,Ambiguous"'
            ),
            allow_blank=True
        )

        categoryValidation.showErrorMessage = True

        categoryValidation.error = (
            "Select a category from the available list."
        )

        sheet.add_data_validation(categoryValidation)

        categoryValidation.add(
            f"C2:C{len(review) + 1}"
        )

        # Record the reviewer's confidence separately.
        confidenceValidation = DataValidation(
            type="list",
            formula1='"High,Medium,Low"',
            allow_blank=True
        )

        confidenceValidation.showErrorMessage = True

        sheet.add_data_validation(confidenceValidation)

        confidenceValidation.add(
            f"D2:D{len(review) + 1}"
        )

    return workbookPath


def main():
    """Prepare the private category-review materials."""

    print("=" * 60)
    print("STUDENT COMPLAINT AI - CATEGORY QUALITY REVIEW")
    print("=" * 60)

    configuration = baseline.loadConfiguration()

    development = planner.loadDevelopmentPool(
        configuration
    )

    if len(development) != 268:
        raise ValueError(
            "Unexpected development dataset size."
        )

    # Protect any previously completed review from overwriting.
    if outputFolder.exists():
        raise FileExistsError(
            "The category review folder already exists. "
            "Preserve the existing review before repeating."
        )

    review, answerKey = prepareReview(development)

    outputFolder.mkdir(parents=True)

    workbookPath = saveWorkbook(review)

    answerKey.to_csv(
        outputFolder / "ReviewKey.csv",
        index=False
    )

    print("\nREVIEW SAMPLE SUMMARY")
    print("-" * 60)

    print(
        answerKey[categoryColumn]
        .value_counts()
        .to_string()
    )

    print("\nTotal review records:", len(review))

    print(
        "Distinct complaint groups:",
        answerKey[groupColumn].nunique()
    )

    print("\nOriginal labels hidden from review workbook.")
    print("Original datasets remain unchanged.")
    print("Independent test dataset was not accessed.")
    print("No model training was performed.")

    print("\nReview workbook:")
    print(workbookPath)

    print("\nCategory review preparation completed.")


# Execute the review preparation as a Python module.
if __name__ == "__main__":
    main()
