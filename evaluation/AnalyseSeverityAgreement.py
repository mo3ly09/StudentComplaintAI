"""StudentComplaintAI - blinded severity annotation agreement analysis.

Compare completed AI-assisted review decisions with existing annotations.
This diagnostic uses only the verified development data. Ambiguous reviews
are retained in nominal agreement and excluded from ordinal statistics.
No original annotation is replaced and no individual text is exported.
"""

from pathlib import Path
from collections import Counter
import hashlib
import json
import math
import tempfile
import shutil

import numpy as np
import pandas as pd
import sklearn
from openpyxl import load_workbook
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / "data/review/SeverityAudit"
OUTPUT = ROOT / "results/severityAgreement"
LEVELS = ["Low", "Medium", "High", "Urgent"]
REVIEW_LEVELS = LEVELS + ["Ambiguous"]
RANKS = dict(zip(LEVELS, range(4)))
CONFIDENCE = ["High", "Medium", "Low"]
SAMPLE = {"Low": 18, "Medium": 12, "High": 12, "Urgent": 12}
HEADERS = ["Review ID", "Complaint Description", "Review Severity", "Confidence", "Review Notes"]


def checksum(path):
    """Fingerprint files without modifying them."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def textHash(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def readReview(path):
    """Read literal review values and reject missing, duplicate or invalid entries."""
    book = load_workbook(path, read_only=True, data_only=False)
    records = {}
    try:
        sheet = book["Severity Review"]
        rows = sheet.iter_rows(min_col=1, max_col=5)
        if [cell.value for cell in next(rows)] != HEADERS:
            raise ValueError("Review workbook headers differ from the original template.")
        for cells in rows:
            if all(cell.value is None for cell in cells):
                continue
            if any(cell.data_type == "f" for cell in cells):
                raise ValueError("Unexpected formula in review data.")
            values = [cell.value for cell in cells]
            if any(not isinstance(value, str) or not value.strip() for value in values):
                raise ValueError("A required review field is missing or invalid.")
            identifier, description, severity, confidence, notes = values
            identifier, severity, confidence = identifier.strip(), severity.strip(), confidence.strip()
            if identifier in records or severity not in REVIEW_LEVELS or confidence not in CONFIDENCE:
                raise ValueError("Duplicate review ID or invalid assessment value.")
            # Store a fingerprint rather than retaining or exporting the complaint text.
            records[identifier] = {"DescriptionSHA256": textHash(description),
                                   "ReviewSeverity": severity, "Confidence": confidence}
    finally:
        book.close()
    if set(records) != {f"SR{i:03d}" for i in range(1, 55)}:
        raise ValueError("Expected exactly 54 original review identifiers.")
    return records


def matchReview(review, key, expected):
    """Validate the private key against regenerated sample and match by ID."""
    if key.get("Experiment") != "SeverityAnnotationReview" or key.get("RandomSeed") != 42:
        raise ValueError("Unexpected review key configuration.")
    if key.get("OriginalSeverityCounts") != SAMPLE or key.get("Records") != expected:
        raise ValueError("Private review key differs from the reproducible development sample.")
    if Counter(row["OriginalSeverity"] for row in expected) != SAMPLE:
        raise ValueError("Unexpected original severity sample distribution.")
    if len({row["ComplaintGroup"] for row in expected}) != 54:
        raise ValueError("Review records must come from 54 different groups.")
    matched = []
    for row in expected:
        assessment = review[row["ReviewID"]]
        if assessment["DescriptionSHA256"] != row["DescriptionSHA256"]:
            raise ValueError("A complaint description changed after review preparation.")
        matched.append({"OriginalSeverity": row["OriginalSeverity"],
                        "ReviewSeverity": assessment["ReviewSeverity"],
                        "Confidence": assessment["Confidence"]})
    return pd.DataFrame(matched)


def agreement(frame):
    """Count exact agreement; ambiguous decisions remain visible in the denominator."""
    total = len(frame)
    same = int(frame.OriginalSeverity.eq(frame.ReviewSeverity).sum())
    ambiguous = int(frame.ReviewSeverity.eq("Ambiguous").sum())
    resolved = total - ambiguous
    return {"ReviewedRecords": total, "MatchingRecords": same,
            "NonMatchingRecords": total - same, "AmbiguousRecords": ambiguous,
            "NonAmbiguousDisagreements": resolved - same,
            "AgreementPercent": 100 * same / total if total else None,
            "NonAmbiguousAgreementPercent": 100 * same / resolved if resolved else None}


def kappa(frame, labels, weights=None):
    """Return null for undefined kappa rather than writing non-standard JSON."""
    if frame.empty or len(set(frame.OriginalSeverity) | set(frame.ReviewSeverity)) < 2:
        return None
    result = float(cohen_kappa_score(frame.OriginalSeverity, frame.ReviewSeverity,
                                     labels=labels, weights=weights))
    return result if math.isfinite(result) else None


def analyse(frame):
    """Compute nominal and ordered agreement without treating either label as truth."""
    resolved = frame.loc[frame.ReviewSeverity.ne("Ambiguous")].copy()
    original = resolved.OriginalSeverity.map(RANKS).to_numpy(dtype=int)
    reviewed = resolved.ReviewSeverity.map(RANKS).to_numpy(dtype=int)
    difference = reviewed - original
    absolute = np.abs(difference)
    matrix = pd.crosstab(frame.OriginalSeverity, frame.ReviewSeverity).reindex(
        index=LEVELS, columns=REVIEW_LEVELS, fill_value=0)
    matrix.index.name = "Original Severity"
    severityRows = [dict(OriginalSeverity=level, **agreement(frame.loc[frame.OriginalSeverity.eq(level)]))
                    for level in LEVELS]
    confidenceRows = [dict(Confidence=level, **agreement(frame.loc[frame.Confidence.eq(level)]))
                      for level in CONFIDENCE]
    distanceRows = [{"AbsoluteRankDifference": rank, "Records": int((absolute == rank).sum())}
                    for rank in range(4)]
    severe = original >= RANKS["High"]
    reviewSevere = reviewed >= RANKS["High"]
    summary = {**agreement(frame),
               "NonAmbiguousRecords": len(resolved),
               "ReviewSeverityDistribution": {level: int(frame.ReviewSeverity.eq(level).sum()) for level in REVIEW_LEVELS},
               "ConfidenceDistribution": {level: int(frame.Confidence.eq(level).sum()) for level in CONFIDENCE},
               "CohenKappaIncludingAmbiguous": kappa(frame, REVIEW_LEVELS),
               "CohenKappaExcludingAmbiguous": kappa(resolved, LEVELS),
               "LinearWeightedKappa": kappa(resolved, LEVELS, "linear"),
               "QuadraticWeightedKappa": kappa(resolved, LEVELS, "quadratic"),
               "OrdinalMeanAbsoluteDifference": float(absolute.mean()) if len(absolute) else None,
               "WithinOneLevelPercent": 100 * int((absolute <= 1).sum()) / len(absolute) if len(absolute) else None,
               "ReviewLowerThanOriginal": int((difference < 0).sum()),
               "ReviewHigherThanOriginal": int((difference > 0).sum()),
               "OriginalHighUrgentNonAmbiguous": int(severe.sum()),
               "OriginalHighUrgentReviewedBelowHigh": int((severe & ~reviewSevere).sum()),
               "OriginalLowMediumReviewedHighUrgent": int((~severe & reviewSevere).sum()),
               "OriginalUrgentReviewedUrgent": int(((original == 3) & (reviewed == 3)).sum()),
               "OriginalUrgentNonAmbiguous": int((original == 3).sum()),
               "CategoryResults": severityRows, "ConfidenceResults": confidenceRows,
               "RankDistanceResults": distanceRows}
    return summary, matrix, severityRows, confidenceRows, distanceRows


def main():
    """Verify the original sample and export only aggregate diagnostic evidence."""
    from evaluation import EvaluateSeverityBaselines as baseline
    from evaluation import PrepareSeverityReview as preparation

    if OUTPUT.exists():
        raise FileExistsError("Agreement results already exist; preserve them before repeating.")
    workbook = PRIVATE / "SeverityReview.xlsx"
    keyPath = PRIVATE / "SeverityReviewKey.json"
    # Read the completed workbook before opening the original label key.
    reviewHash, keyHash = checksum(workbook), checksum(keyPath)
    review = readReview(workbook)
    key = json.loads(keyPath.read_text(encoding="utf-8"))
    sources, fingerprints = baseline.loadSources(baseline.dataFolder, baseline.sourceFiles)
    if key.get("SourceChecksums") != fingerprints:
        raise ValueError("Review key source checksums do not match the development data.")
    train, valid, removed = baseline.restoreSeverity(sources)
    development = pd.concat([train, valid], ignore_index=True)
    if (len(train), len(valid), removed, development[preparation.GROUP].nunique()) != (214, 54, 5, 153):
        raise ValueError("Unexpected development split structure.")
    selected = preparation.selectSample(development)
    expected = [{"ReviewID": f"SR{i:03d}", "OriginalSeverity": str(row[preparation.SEVERITY]),
                 "ComplaintGroup": str(row[preparation.GROUP]),
                 "DescriptionSHA256": textHash(str(row[preparation.TEXT]))}
                for i, row in enumerate(selected, 1)]
    frame = matchReview(review, key, expected)
    statistics, matrix, severityRows, confidenceRows, distanceRows = analyse(frame)
    summary = {"Experiment": "SeverityAnnotationAgreement", "ReviewMethod": "AI-assisted text-only diagnostic review",
               "IndependentHumanAnnotationStudy": False, "StudentConfirmationVerifiedByScript": False,
               "SampleSelection": SAMPLE, "DistinctComplaintGroups": 54,
               "SourceChecksums": fingerprints, "ReviewWorkbookSHA256": reviewHash,
               "ReviewKeySHA256": keyHash, "ScikitLearnVersion": sklearn.__version__,
               "ReviewKeyAndDescriptionsVerified": True, **statistics,
               "OriginalLabelsModified": False, "IndependentTestAccessed": False, "TrainingPerformed": False,
               "Interpretation": "Targeted group sample; not population agreement. Disagreements are not proven errors. Ordinal measures exclude ambiguous reviews; ranks assume equal steps."}
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix="SeverityAgreement-", dir=OUTPUT.parent))
    try:
        (temporary / "SeverityAgreementSummary.json").write_text(json.dumps(summary, indent=4, allow_nan=False), encoding="utf-8")
        matrix.to_csv(temporary / "SeverityAgreementMatrix.csv")
        pd.DataFrame(severityRows).to_csv(temporary / "SeverityAgreementByLevel.csv", index=False)
        pd.DataFrame(confidenceRows).to_csv(temporary / "SeverityAgreementByConfidence.csv", index=False)
        pd.DataFrame(distanceRows).to_csv(temporary / "SeverityRankDistance.csv", index=False)
        # Recheck every private input before publishing aggregate results locally.
        if checksum(workbook) != reviewHash or checksum(keyPath) != keyHash:
            raise ValueError("Review input changed during analysis.")
        for name, fingerprint in fingerprints.items():
            if baseline.checksum(baseline.dataFolder / baseline.sourceFiles[name][0]) != fingerprint:
                raise ValueError("Development source changed during analysis.")
        if OUTPUT.exists():
            raise FileExistsError("Output directory appeared; refusing to overwrite.")
        temporary.rename(OUTPUT)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    print("STUDENT COMPLAINT AI - SEVERITY ANNOTATION AGREEMENT")
    print(f"Reviewed records: {len(frame)}; distinct groups: 54")
    print(f"Exact agreement: {statistics['AgreementPercent']:.2f}%")
    print(f"Ambiguous records: {statistics['AmbiguousRecords']}")
    print(f"Linear weighted kappa: {statistics['LinearWeightedKappa']}")
    print(f"Quadratic weighted kappa: {statistics['QuadraticWeightedKappa']}")
    print("No original labels modified; no held-out data accessed; no training performed.")
    print(f"Agreement results: {OUTPUT}")


if __name__ == "__main__":
    main()
