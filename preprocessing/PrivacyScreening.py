"""
StudentComplaintAI - Dataset Privacy Screening

Student: Mohammed Aly
Module: 6500CSQR - Final Year Project

This script performs preliminary privacy screening of the
approved university complaint dataset and generates a local
Excel workbook for manual review.

Potential identifiers and sensitive information are flagged
without modifying the original dataset.

Automated screening supports, but does not replace, manual
privacy assessment.
"""

from pathlib import Path
import re
import pandas as pd

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.worksheet.datavalidation import DataValidation


# Locate the project directories independently of the terminal path.
projectRoot = Path(__file__).resolve().parents[1]
rawFolder = projectRoot / "data" / "raw"
reviewFolder = projectRoot / "data" / "review"

reviewPath = reviewFolder / "PrivacyReview.xlsx"


# These patterns identify possible privacy concerns.
# A detected pattern does not necessarily indicate personal data.
privacyPatterns = {
    "Possible email address": (
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
    ),

    "Possible telephone number": (
        r"(?<!\w)\+?\d(?:[\s().-]*\d){6,14}(?!\w)"
    ),

    "Possible student identifier": (
        r"\b(?:student\s*id|student\s*number|registration\s*number)"
        r"\s*[:#-]?\s*[A-Za-z0-9-]{4,}\b"
    ),

    "Possible personal name reference": (
        r"\b(?:my name is|named|mr\.?|mrs\.?|ms\.?|dr\.?)"
        r"\s+[A-Z][a-z]+"
    ),

    "Possible web address": (
        r"https?://\S+|www\.\S+"
    ),

    "Potentially sensitive subject": (
        r"\b(?:medical|diagnosis|disability|depression|anxiety|"
        r"harassment|assault|abuse|discrimination|illness|"
        r"mental health|suicide|pregnancy)\b"
    )
}


def screenComplaint(complaint):
    """Identify possible privacy concerns in complaint text."""

    detectedFlags = []

    for description, pattern in privacyPatterns.items():

        if re.search(pattern, complaint, flags=re.IGNORECASE):
            detectedFlags.append(description)

    return detectedFlags


def loadDataset(filename):
    """Load an original dataset and verify the required fields."""

    filePath = rawFolder / filename

    if not filePath.is_file():
        raise FileNotFoundError(
            f"Required dataset not found: {filePath}"
        )

    dataset = pd.read_csv(
        filePath,
        dtype=str,
        keep_default_na=False
    )

    requiredColumns = {"ID", "Complaint_Description"}

    missingColumns = requiredColumns - set(dataset.columns)

    if missingColumns:
        raise ValueError(
            f"Missing required columns: {sorted(missingColumns)}"
        )

    if dataset["ID"].str.strip().eq("").any():
        raise ValueError(f"Empty record identifiers in {filename}")

    if dataset["ID"].duplicated().any():
        raise ValueError(f"Duplicate record identifiers in {filename}")

    return dataset


def formatWorkbook(sheet):
    """Apply a readable layout to the local review workbook."""

    headerFill = PatternFill(
        fill_type="solid",
        fgColor="243447"
    )

    for cell in sheet[1]:
        cell.fill = headerFill
        cell.font = Font(color="FFFFFF", bold=True)

        cell.alignment = Alignment(
            horizontal="center",
            vertical="center",
            wrap_text=True
        )

    # Keep column headings visible while reviewing complaints.
    sheet.freeze_panes = "C2"
    sheet.auto_filter.ref = sheet.dimensions

    columnWidths = {
        "A": 15,
        "B": 15,
        "C": 85,
        "D": 45,
        "E": 20,
        "F": 85
    }

    for column, width in columnWidths.items():
        sheet.column_dimensions[column].width = width

    # Highlight records that require particular attention.
    warningFill = PatternFill(
        fill_type="solid",
        fgColor="FFF2CC"
    )

    for row in sheet.iter_rows(min_row=2):

        for cell in row:
            cell.alignment = Alignment(
                vertical="top",
                wrap_text=True
            )

        if row[3].value != "None detected":
            row[3].fill = warningFill

    # Restrict review decisions to three consistent options.
    decisionValidation = DataValidation(
        type="list",
        formula1='"KEEP,REDACT,EXCLUDE"',
        allow_blank=True
    )

    decisionValidation.showErrorMessage = True
    decisionValidation.errorTitle = "Invalid review decision"
    decisionValidation.error = (
        "Select KEEP, REDACT or EXCLUDE."
    )

    sheet.add_data_validation(decisionValidation)

    decisionValidation.add(
        f"E2:E{sheet.max_row}"
    )


def createReviewWorkbook(datasets):
    """Create a private workbook for reviewing every complaint."""

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Privacy Review"

    sheet.append([
        "Dataset Split",
        "Record ID",
        "Original Complaint",
        "Privacy Flags",
        "Review Decision",
        "Redacted Complaint"
    ])

    totalRecords = 0
    flaggedRecords = 0

    flagCounts = {
        description: 0
        for description in privacyPatterns
    }

    # Process both original splits without displaying complaint text.
    # Classification labels are omitted from the privacy workbook.
    for splitName, dataset in datasets:

        for record in dataset.to_dict("records"):

            complaint = record["Complaint_Description"]
            flags = screenComplaint(complaint)

            totalRecords += 1

            if flags:
                flaggedRecords += 1

                for flag in flags:
                    flagCounts[flag] += 1

            flagText = (
                "; ".join(flags)
                if flags
                else "None detected"
            )

            sheet.append([
                splitName,
                record["ID"],
                complaint,
                flagText,
                "",
                ""
            ])

            # Store complaint text as literal text, not an Excel formula.
            sheet.cell(sheet.max_row, 3).data_type = "s"

    formatWorkbook(sheet)

    workbook.save(reviewPath)

    # Return aggregate statistics without exposing complaint records.
    return totalRecords, flaggedRecords, flagCounts


def main():
    """Run the initial privacy screening process."""

    print("=" * 60)
    print("STUDENT COMPLAINT AI - PRIVACY SCREENING")
    print("=" * 60)

    try:

        reviewFolder.mkdir(parents=True, exist_ok=True)

        # Protect any manual review work from accidental overwriting.
        if reviewPath.exists():
            raise FileExistsError(
                "PrivacyReview.xlsx already exists. "
                "The existing review workbook will not be overwritten."
            )

        train = loadDataset("train.csv")
        test = loadDataset("test.csv")

        datasets = [
            ("Training", train),
            ("Testing", test)
        ]

        total, flagged, flagCounts = createReviewWorkbook(datasets)

        print("\nPRIVACY SCREENING SUMMARY")
        print("-" * 60)

        print("Total records screened:", total)
        print("Records with potential concerns:", flagged)
        print("Records without detected concerns:", total - flagged)

        print("\nPotential Privacy Concerns")
        print("-" * 60)

        for description, count in flagCounts.items():
            print(f"{description}: {count}")

        print("\nManual review required for all records.")
        print("Classification labels excluded from review workbook.")
        print("Original dataset files remain unchanged.")

        print("\nReview workbook created:")
        print(reviewPath)

        print("\nPrivacy screening completed successfully.")
        print("=" * 60)

    except (OSError, ValueError, pd.errors.ParserError) as error:

        print(f"\nPrivacy Screening Error: {error}")
        raise SystemExit(1)


# Execute the screening process when the script is run directly.
if __name__ == "__main__":
    main()
