"""StudentComplaintAI - development-only severity annotation diagnostics.

Investigate minority-class coverage, complaint-group concentration and
variation in severity annotations. Reuse the verified baseline loader so
that this analysis follows exactly the same development split as training.
No test records, model training, relabelling or individual text exports.
"""

from pathlib import Path
import json

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/severityDiversity"
LEVELS = ["Low", "Medium", "High", "Urgent"]
RANKS = dict(zip(LEVELS, range(len(LEVELS))))
GROUP = "Complaint_Group_ID"
SEVERITY = "Severity"
CATEGORY = "Category"
TEXT = "Complaint_Description"


def analyse(train, validation):
    """Summarise annotation coverage without retaining group identifiers."""
    development = pd.concat([train, validation], ignore_index=True)
    diversity, variation, categories = [], [], []

    for split, frame in (("Training", train), ("Validation", validation),
                         ("Development", development)):
        groupRanges = frame.assign(Rank=frame[SEVERITY].map(RANKS)).groupby(GROUP)["Rank"].agg(
            ["min", "max", "nunique"]
        )
        spans = groupRanges["max"] - groupRanges["min"]
        variation.append({
            "Split": split,
            "Records": len(frame),
            "DistinctGroups": len(groupRanges),
            "SingleSeverityGroups": int((groupRanges["nunique"] == 1).sum()),
            "MixedSeverityGroups": int((groupRanges["nunique"] > 1).sum()),
            "GroupsWithRankSpan0": int((spans == 0).sum()),
            "GroupsWithRankSpan1": int((spans == 1).sum()),
            "GroupsWithRankSpan2": int((spans == 2).sum()),
            "GroupsWithRankSpan3": int((spans == 3).sum()),
        })

        for level in LEVELS:
            subset = frame.loc[frame[SEVERITY].eq(level)]
            counts = subset.groupby(GROUP).size()
            groups = len(counts)
            records = len(subset)
            # Count each group once for a level even when it has many paraphrases.
            # Groups may appear in more than one level, so group counts are not additive.
            diversity.append({
                "Split": split, "Severity": level, "Records": records,
                "DistinctGroups": groups,
                "RecordsPerGroup": records / groups if groups else None,
                "LargestGroupRecordsAtLevel": int(counts.max()) if groups else 0,
                "LargestGroupSharePercent": 100 * int(counts.max()) / records if records else None,
                "GroupsAlsoContainingOtherLevels": int((groupRanges.loc[counts.index, "nunique"] > 1).sum()),
                "MeanWords": float(subset[TEXT].str.split().str.len().mean()) if records else None,
            })

        # Category labels are descriptive annotations here, not input features.
        for category in sorted(frame[CATEGORY].unique()):
            for level in LEVELS:
                subset = frame.loc[frame[CATEGORY].eq(category) & frame[SEVERITY].eq(level)]
                categories.append({"Split": split, "Category": category, "Severity": level,
                                   "Records": len(subset), "DistinctGroups": int(subset[GROUP].nunique())})
    return diversity, variation, categories


def main():
    """Check source integrity, run the audit and save aggregate research evidence."""
    from evaluation import EvaluateSeverityBaselines as baseline

    if OUTPUT.exists():
        raise FileExistsError(f"Output already exists; preserve it before repeating: {OUTPUT}")

    # The established loader validates the original checksums and checks
    # duplicate annotation consistency, split membership and group separation.
    sources, fingerprints = baseline.loadSources(baseline.dataFolder, baseline.sourceFiles)
    train, validation, removed = baseline.restoreSeverity(sources)
    development = pd.concat([train, validation], ignore_index=True)
    if (len(train), len(validation), removed, development[GROUP].nunique()) != (214, 54, 5, 153):
        raise ValueError("Unexpected development split structure.")
    if set(development[SEVERITY]) != set(LEVELS):
        raise ValueError("Unexpected severity labels.")

    diversity, variation, categories = analyse(train, validation)
    if any(baseline.checksum(baseline.dataFolder / baseline.sourceFiles[name][0]) != digest
           for name, digest in fingerprints.items()):
        raise ValueError("Source files changed during the audit.")

    summary = {
        "Experiment": "DevelopmentSeverityDiversity",
        "TrainingRecords": len(train), "ValidationRecords": len(validation),
        "DevelopmentRecords": len(development), "RepeatedTextsRemoved": removed,
        "DevelopmentGroups": int(development[GROUP].nunique()),
        "SeverityMapping": RANKS, "SourceChecksums": fingerprints,
        "SourceFilesUnchanged": True, "IndependentTestAccessed": False,
        "ExternalDataUsed": False, "LabelsModified": False, "TrainingPerformed": False,
        "GroupCountsMayOverlapAcrossSeverityLevels": True,
        "Interpretation": "Mixed-severity groups are diagnostic observations, not proof of incorrect annotations. Rank spans assume equally spaced ordinal levels.",
        "GroupVariation": variation, "SeverityDiversity": diversity,
    }
    OUTPUT.mkdir(parents=True, exist_ok=False)
    for filename, rows in (("SeverityDiversity.csv", diversity), ("SeverityGroupVariation.csv", variation),
                           ("CategorySeverityCoverage.csv", categories)):
        pd.DataFrame(rows).to_csv(OUTPUT / filename, index=False)
    (OUTPUT / "SeverityDiversitySummary.json").write_text(json.dumps(summary, indent=4, allow_nan=False), encoding="utf-8")
    print("STUDENT COMPLAINT AI - SEVERITY DIVERSITY")
    print(pd.DataFrame(diversity).to_string(index=False))
    print("\nGROUP VARIATION")
    print(pd.DataFrame(variation).to_string(index=False))
    print("\nAudit completed. No complaint descriptions or group identifiers exported.")
    print("No model training, label changes or held-out test access.")
    print(f"Results: {OUTPUT}")


if __name__ == "__main__":
    main()
