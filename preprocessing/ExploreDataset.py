"""
StudentComplaintAI - Exploratory Data Analysis

Author: Mohammed Aly
Module: 6500CSQR - Final Year Project
Supervisor: Dr. Hafeez Ur Rehman

This script investigates the characteristics of the
privacy-screened training dataset before model development.

The analysis examines category imbalance, complaint severity,
departmental routing, text lengths and complaint group sizes.

Only aggregate statistics and research figures are exported.
The independent testing dataset is not used in this analysis.
"""

from pathlib import Path

import pandas as pd
import matplotlib

# Use a non-interactive backend to save figures directly.
matplotlib.use("Agg")

import matplotlib.pyplot as plt


# Locate the prepared dataset and research output directory.
projectRoot = Path(__file__).resolve().parents[1]

datasetPath = (
    projectRoot / "data" / "processed" / "trainPool.csv"
)

outputFolder = projectRoot / "results" / "eda"


# Consistent figure styling for the final research report.
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 15,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white"
})


def loadDataset():
    """Load and validate the prepared training pool."""

    if not datasetPath.is_file():
        raise FileNotFoundError(
            "Prepared training dataset was not found. "
            "Run PrepareDataset.py first."
        )

    dataset = pd.read_csv(
        datasetPath,
        dtype=str,
        keep_default_na=False
    )

    requiredColumns = {
        "Complaint_Description",
        "Category",
        "Severity",
        "Primary_Department",
        "Complaint_Group_ID"
    }

    missingColumns = requiredColumns - set(dataset.columns)

    if missingColumns:
        raise ValueError(
            f"Missing required columns: {sorted(missingColumns)}"
        )

    if dataset.empty:
        raise ValueError("The training dataset is empty.")

    for column in requiredColumns:

        if dataset[column].str.strip().eq("").any():
            raise ValueError(
                f"Empty values detected in {column}."
            )

    return dataset


def saveFigure(figure, filename):
    """Export a high-resolution figure for academic reporting."""

    figure.tight_layout()

    figure.savefig(
        outputFolder / filename,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(figure)


def createDistributionChart(counts, title, filename, colour):
    """Visualise a categorical frequency distribution."""

    counts = counts.sort_values()

    figure, axis = plt.subplots(figsize=(10, 6))

    bars = axis.barh(
        counts.index,
        counts.values,
        color=colour,
        edgecolor="white"
    )

    # Display exact frequencies beside each bar.
    axis.bar_label(
        bars,
        padding=5,
        fontsize=11
    )

    axis.set_title(title, pad=18)
    axis.set_xlabel("Number of complaints")

    axis.set_xlim(
        0,
        counts.max() * 1.18
    )

    axis.set_axisbelow(True)

    axis.grid(
        axis="x",
        linestyle="--",
        alpha=0.25
    )

    saveFigure(figure, filename)


def analyseTextLengths(dataset):
    """Examine complaint lengths using whitespace-based word counts."""

    # Word counts provide a preliminary length analysis.
    # Transformer token counts will be measured separately.
    wordCounts = (
        dataset["Complaint_Description"]
        .str.split()
        .str.len()
    )

    figure, axis = plt.subplots(figsize=(10, 6))

    axis.hist(
        wordCounts,
        bins=20,
        color="#287D8E",
        edgecolor="white"
    )

    medianLength = wordCounts.median()

    axis.axvline(
        medianLength,
        color="#C45A32",
        linestyle="--",
        linewidth=2,
        label=f"Median: {medianLength:.1f} words"
    )

    axis.set_title(
        "Distribution of Complaint Text Lengths",
        pad=18
    )

    axis.set_xlabel("Number of words")
    axis.set_ylabel("Number of complaints")

    axis.legend(frameon=False)

    axis.set_axisbelow(True)

    axis.grid(
        axis="y",
        linestyle="--",
        alpha=0.25
    )

    saveFigure(
        figure,
        "TextLengthDistribution.png"
    )

    return wordCounts


def analyseComplaintGroups(dataset):
    """Examine the number of related complaints within each group."""

    groupSizes = (
        dataset["Complaint_Group_ID"].value_counts()
    )

    groupDistribution = (
        groupSizes.value_counts().sort_index()
    )

    figure, axis = plt.subplots(figsize=(10, 6))

    bars = axis.bar(
        groupDistribution.index,
        groupDistribution.values,
        color="#7656A6",
        edgecolor="white"
    )

    axis.bar_label(bars, padding=4)

    axis.set_title(
        "Complaint Group Size Distribution",
        pad=18
    )

    axis.set_xlabel("Number of complaints per group")
    axis.set_ylabel("Number of complaint groups")

    axis.set_xticks(groupDistribution.index)

    axis.set_ylim(
        0,
        groupDistribution.max() * 1.18
    )

    axis.set_axisbelow(True)

    axis.grid(
        axis="y",
        linestyle="--",
        alpha=0.25
    )

    saveFigure(
        figure,
        "ComplaintGroupDistribution.png"
    )

    return groupSizes


def analyseRepeatedTexts(dataset):
    """Identify repeated texts and potential label inconsistencies."""

    inspection = dataset.copy()

    # Normalise text temporarily for comparison without
    # altering the actual complaint descriptions.
    inspection["ComparisonText"] = (
        inspection["Complaint_Description"]
        .str.casefold()
        .str.split()
        .str.join(" ")
    )

    repeatedRecords = (
        inspection["ComparisonText"].duplicated().sum()
    )

    textGroups = inspection.groupby("ComparisonText")

    conflictingCategories = (
        textGroups["Category"].nunique() > 1
    ).sum()

    conflictingSeverity = (
        textGroups["Severity"].nunique() > 1
    ).sum()

    multipleComplaintGroups = (
        textGroups["Complaint_Group_ID"].nunique() > 1
    ).sum()

    # Return counts only to avoid exposing individual complaints.
    return {
        "Repeated records": int(repeatedRecords),
        "Texts with conflicting categories": int(
            conflictingCategories
        ),
        "Texts with conflicting severity labels": int(
            conflictingSeverity
        ),
        "Texts assigned to multiple complaint groups": int(
            multipleComplaintGroups
        )
    }


def main():
    """Run the complete exploratory data analysis."""

    print("=" * 60)
    print("STUDENT COMPLAINT AI - EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    try:

        dataset = loadDataset()

        outputFolder.mkdir(
            parents=True,
            exist_ok=True
        )

        # Analyse the distribution of classification targets.
        categoryCounts = dataset["Category"].value_counts()

        createDistributionChart(
            categoryCounts,
            "Training Complaint Category Distribution",
            "CategoryDistribution.png",
            "#315B85"
        )

        # Examine the labels available for urgency prediction.
        severityCounts = dataset["Severity"].value_counts()

        createDistributionChart(
            severityCounts,
            "Complaint Severity Distribution",
            "SeverityDistribution.png",
            "#C48436"
        )

        # Analyse the primary destinations for departmental routing.
        departmentCounts = (
            dataset["Primary_Department"].value_counts()
        )

        createDistributionChart(
            departmentCounts,
            "Primary Department Distribution",
            "DepartmentDistribution.png",
            "#39866F"
        )

        wordCounts = analyseTextLengths(dataset)

        groupSizes = analyseComplaintGroups(dataset)

        duplicateResults = analyseRepeatedTexts(dataset)

        # The imbalance ratio compares the largest category
        # with the smallest represented category.
        imbalanceRatio = (
            categoryCounts.max() / categoryCounts.min()
        )

        summary = [
            "STUDENT COMPLAINT AI - EDA SUMMARY",
            "=" * 60,
            f"Training records analysed: {len(dataset)}",
            f"Complaint categories: {len(categoryCounts)}",
            f"Severity levels: {len(severityCounts)}",
            f"Primary departments: {len(departmentCounts)}",
            f"Unique complaint groups: {len(groupSizes)}",
            "",
            "CATEGORY DISTRIBUTION",
            "-" * 60,
            categoryCounts.to_string(),
            "",
            "SEVERITY DISTRIBUTION",
            "-" * 60,
            severityCounts.to_string(),
            "",
            "PRIMARY DEPARTMENT DISTRIBUTION",
            "-" * 60,
            departmentCounts.to_string(),
            "",
            "CLASS IMBALANCE",
            "-" * 60,
            f"Largest category: {categoryCounts.idxmax()}",
            f"Smallest category: {categoryCounts.idxmin()}",
            f"Imbalance ratio: {imbalanceRatio:.2f}:1",
            "",
            "COMPLAINT LENGTH STATISTICS",
            "-" * 60,
            f"Minimum words: {wordCounts.min()}",
            f"Maximum words: {wordCounts.max()}",
            f"Mean words: {wordCounts.mean():.2f}",
            f"Median words: {wordCounts.median():.2f}",
            "",
            "COMPLAINT GROUP STATISTICS",
            "-" * 60,
            f"Unique groups: {len(groupSizes)}",
            f"Largest group size: {groupSizes.max()}",
            f"Mean group size: {groupSizes.mean():.2f}",
            "",
            "REPEATED TEXT ANALYSIS",
            "-" * 60
        ]

        for description, count in duplicateResults.items():

            summary.append(
                f"{description}: {count}"
            )

        summary.extend([
            "",
            "Independent test data was not used.",
            "No complaint descriptions were exported.",
            "Five research figures were generated.",
            "",
            "Exploratory data analysis completed successfully."
        ])

        summaryText = "\n".join(summary)

        # Preserve aggregate evidence for the research report.
        summaryPath = outputFolder / "EDASummary.txt"

        summaryPath.write_text(
            summaryText,
            encoding="utf-8"
        )

        print()
        print(summaryText)

        print("\nResearch output directory:")
        print(outputFolder)

        print("=" * 60)

    except (OSError, ValueError, pd.errors.ParserError) as error:

        print(f"\nEDA Error: {error}")

        raise SystemExit(1)


# Run the analysis only when executed as the main script.
if __name__ == "__main__":
    main()
