"""Verify inference contract using isolated stubs and invented complaints.

No database, held-out files, real complaint descriptions or training are used.
Use --unit-only to run dependency-free contract tests without prepared models.
"""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import unittest

from application import ModelRegistry as reg
from application import InferenceService as inference

OUTPUT = reg.ROOT / "results/modelIntegrationFoundation/InferenceVerification.json"


class StubRegistry:
    def verify(self, task):
        return Path(task)


def fixedLoader(scores, truncated):
    return lambda path: lambda text: (scores, truncated)


def brokenLoader(path):
    raise FileNotFoundError("invented missing file")


def brokenPredictor(path):
    def predict(text):
        raise RuntimeError("invented inference error")
    return predict


def stubService(**overrides):
    loaders = {
        "Category": fixedLoader([.6, .1, .1, .1, .1], False),
        "Severity": fixedLoader([.1, .4, .3, .2], None),
        "Routing": fixedLoader([.1, .1, .1, .3, .1, .1, .05, .05, .05, .05], False),
    }
    loaders.update(overrides)
    return inference.InferenceService(StubRegistry(), loaders)


class ContractTests(unittest.TestCase):
    def testCategoryOneSuggestionAndNoThreshold(self):
        result = stubService().run("Category", "Invented complaint")
        self.assertEqual((result.outcome, result.threshold, result.reviewFlag), ("Success", None, False))
        self.assertEqual(len(result.suggestions), 1)
        self.assertEqual(result.suggestions[0].label, "Academic")
        self.assertTrue(result.staffConfirmationRequired)

    def testSeverityThresholdBoundary(self):
        result = stubService().run("Severity", "Invented complaint")
        self.assertEqual(result.maximumScore, .4)
        self.assertFalse(result.reviewFlag)
        self.assertIsNone(result.truncated)

    def testSeverityBelowThresholdFlagged(self):
        result = stubService(Severity=fixedLoader([.39, .21, .2, .2], None)).run("Severity", "Invented complaint")
        self.assertTrue(result.reviewFlag)
        self.assertTrue(result.staffConfirmationRequired)
        self.assertEqual(result.suggestions[0].label, "Low")

    def testRoutingThresholdBoundary(self):
        scores = [.2] + [.1] * 7 + [.05, .05]
        result = stubService(Routing=fixedLoader(scores, False)).run("Routing", "Invented complaint")
        self.assertEqual(result.maximumScore, .2)
        self.assertFalse(result.reviewFlag)
        self.assertEqual([s.rank for s in result.suggestions], [1, 2, 3])

    def testRoutingLowScoreAndStableTieRanking(self):
        result = stubService(Routing=fixedLoader([.1] * 10, False)).run("Routing", "Invented complaint")
        self.assertTrue(result.reviewFlag)
        self.assertEqual([s.label for s in result.suggestions], list(reg.DEPARTMENTS[:3]))

    def testUnavailableDoesNotManufactureSuggestions(self):
        category, severity, routing = stubService(Category=brokenLoader).runAll("Invented complaint")
        self.assertEqual(category.outcome, "Unavailable")
        self.assertTrue(category.reviewFlag)
        self.assertIsNone(category.maximumScore)
        self.assertEqual(category.suggestions, ())
        self.assertEqual((severity.outcome, routing.outcome), ("Success", "Success"))

    def testFailedInferenceDoesNotManufactureSuggestions(self):
        category, severity, routing = stubService(Severity=brokenPredictor).runAll("Invented complaint")
        self.assertEqual(severity.outcome, "Failed")
        self.assertTrue(severity.reviewFlag)
        self.assertIsNone(severity.maximumScore)
        self.assertEqual(severity.suggestions, ())
        self.assertEqual((category.outcome, routing.outcome), ("Success", "Success"))

    def testInvalidScoresFailClosed(self):
        for scores in ([float("nan"), .1, .1, .1, .1], [1.1, -.1, 0, 0, 0],
                       [.1] * 5, [.5, .5], [float("inf"), 0, 0, 0, 0]):
            with self.subTest(scores=scores):
                result = stubService(Category=fixedLoader(scores, False)).run("Category", "Invented complaint")
                self.assertEqual(result.outcome, "Failed")
                self.assertEqual(result.suggestions, ())

    def testInvalidDescriptionsRejected(self):
        service = stubService()
        for text in (None, 42, "", "   ", "x" * 4001):
            with self.subTest(textType=type(text).__name__), self.assertRaises(ValueError):
                service.runAll(text)

    def testInvalidTruncationIndicatorFails(self):
        self.assertEqual(stubService(Category=fixedLoader([.6, .1, .1, .1, .1], None))
                         .run("Category", "Invented").outcome, "Failed")

    def testTruncationPreserved(self):
        result = stubService(Category=fixedLoader([.6, .1, .1, .1, .1], True)).run("Category", "Invented")
        self.assertTrue(result.truncated)

    def testUnknownTaskRejected(self):
        with self.assertRaises(ValueError):
            stubService().run("Unknown", "Invented")

    def testCacheLoadsOnce(self):
        calls = []
        def load(path):
            calls.append(path)
            return lambda text: ([.6, .1, .1, .1, .1], False)
        service = stubService(Category=load)
        for _ in range(2):
            self.assertEqual(service.run("Category", "Invented").outcome, "Success")
        self.assertEqual(len(calls), 1)

    def testRegistryRefusesMissingManifest(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(reg.ModelUnavailable):
                reg.Registry(directory)

    def testPinnedWeightsCannotBeReplaced(self):
        with self.assertRaises(reg.ModelUnavailable):
            reg.taskEntry("Category", {"model.safetensors": "0" * 64})
        with self.assertRaises(reg.ModelUnavailable):
            reg.taskEntry("Routing", dict(reg.ROUTING_FILES, **{"model.safetensors": "0" * 64}))

    def testSeverityTamperingRejectedAndEntryCopied(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / reg.SEVERITY_FILE
            path.parent.mkdir(parents=True)
            path.write_bytes(b"invented fixture, not a real model")
            categoryFiles = {key: "a" * 64 for key in ("config.json", "tokenizer_config.json", "tokenizer.json", "vocab.txt")}
            categoryFiles["model.safetensors"] = reg.CATEGORY_WEIGHT
            tasks = {"Category": reg.taskEntry("Category", categoryFiles),
                     "Routing": reg.taskEntry("Routing", reg.ROUTING_FILES),
                     "Severity": reg.taskEntry("Severity", {path.name: reg.checksum(path)})}
            manifest = {"schemaVersion": 1, "sourceHashes": reg.SOURCE_HASHES,
                        "software": reg.SOFTWARE, "tasks": tasks}
            (root / reg.MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
            registered = reg.Registry(root)
            self.assertEqual(registered.verify("Severity"), path)
            entry = registered.entry("Severity")
            entry["configuration"]["threshold"] = 0
            self.assertEqual(registered.entry("Severity")["configuration"]["threshold"], .4)
            path.write_bytes(b"modified synthetic fixture")
            with self.assertRaises(reg.ModelUnavailable):
                registered.verify("Severity")


def runUnitTests():
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ContractTests)
    names = [test._testMethodName for test in suite]
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise RuntimeError("Inference contract tests failed")
    return names


def verifyRealModels():
    registered = reg.Registry()
    prep = json.loads((OUTPUT.parent / "ModelPreparation.json").read_text(encoding="utf-8"))
    for task in reg.TASKS:
        if registered.entry(task)["artifactFingerprint"] != prep["ArtifactFingerprints"][task]:
            raise RuntimeError("Artifact fingerprint differs from preparation evidence")
    service = inference.InferenceService(registered)
    # All examples are invented, not copied from any research dataset.
    cases = [
        ("Short", "The fictional library booking page displays an error when I try to reserve a study room.", False),
        ("Long", "The fictional classroom projector does not show the presentation. " +
         ("projector display problem " * 100), True),
    ]
    summary = []
    for name, text, expectedTruncation in cases:
        for result in service.runAll(text):
            spec = reg.SPECS[result.task]
            if result.outcome != "Success":
                raise RuntimeError(f"Synthetic {name} {result.task} inference: {result.outcome}")
            if (not result.staffConfirmationRequired or len(result.suggestions) != spec.ranks
                    or any(s.label not in spec.labels or not 0 <= s.score <= 1 for s in result.suggestions)
                    or len({s.label for s in result.suggestions}) != spec.ranks
                    or [s.rank for s in result.suggestions] != list(range(1, spec.ranks + 1))
                    or any(a.score < b.score for a, b in zip(result.suggestions, result.suggestions[1:]))
                    or result.maximumScore != result.suggestions[0].score
                    or result.reviewFlag != (spec.threshold is not None and result.maximumScore < spec.threshold)
                    or result.latencyMs < 0
                    or result.truncated != (expectedTruncation if spec.maximumTokens else None)):
                raise RuntimeError(f"Synthetic {name} {result.task} inference contract failed")
            # Do not export text, predictions, scores or individual validation records.
            summary.append({"Case": name, "Task": result.task, "Success": True,
                            "SuggestionCount": len(result.suggestions), "Truncated": result.truncated,
                            "FlagRuleVerified": True, "StaffConfirmationRequired": True})
    return summary, prep["ArtifactFingerprints"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unit-only", action="store_true")
    args = parser.parse_args()
    if not args.unit_only and OUTPUT.exists():
        raise FileExistsError("Verification evidence already exists; preserve it")
    names = runUnitTests()
    if args.unit_only:
        return
    print("Running model-backed synthetic smoke tests...", flush=True)
    records, fingerprints = verifyRealModels()
    report = {"Experiment": "InferenceFoundationVerification", "UnitTestsExecuted": len(names),
              "UnitTestsPassed": len(names), "TestNames": names,
              "SyntheticModelInvocations": len(records), "SyntheticInvocationsPassed": len(records),
              "SyntheticResults": records, "ArtifactFingerprints": fingerprints,
              "IndependentTestAccessed": False, "ResearchDataAccessed": False,
              "TrainingPerformed": False, "ApplicationDatabaseAccessed": False,
              "Limitations": "Contract and smoke tests only; not model accuracy, database persistence or HTTP integration."}
    OUTPUT.write_text(json.dumps(report, indent=4, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=4, allow_nan=False))


if __name__ == "__main__":
    main()
