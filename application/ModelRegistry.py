"""Local, read-only registry for the three frozen model candidates."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
LOCAL = Path("models/application")
MANIFEST = LOCAL / "ModelRegistry.json"
SEVERITY_FILE = LOCAL / "SeverityPipeline.joblib"
CATEGORY_DIR = Path("models/distilbert/classWeightedSeed42/final")
ROUTING_DIR = Path("models/routing/distilbertSeed42/FixedDevelopmentSplitFold0WeightedDistilBERT/final")
CATEGORY_WEIGHT = "15bcd69accdf0f74f69d6124eb8f53d2f5913b66b3174f6138e34610d8071d7f"
ROUTING_FILES = {
    "config.json": "71fc5a3e3e4cc8178f193c9055a3fcf5021614d4d0a004477785d0bf7bfe56d3",
    "model.safetensors": "b96258efed0c134f46b7ab067b1b81b4b7e1d65ea567268e0e82e2d4d469ddaa",
    "special_tokens_map.json": "3c3507f36dff57bce437223db3b3081d1e2b52ec3e56ee55438193ecb2c94dd6",
    "tokenizer.json": "da0e79933b9ed51798a3ae27893d3c5fa4a201126cef75586296df9b4d2c62a0",
    "tokenizer_config.json": "21c3bea73b6711617c657664adcd4d0b02ce20d2db4b2ebdd722a6da8da28bcd",
    "training_args.bin": "e6aa2d2b032e1d7d740760807852d64e9b958cc523ac74dd5b0dc57abfa9d0cb",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
}
SOURCE_HASHES = {
    "DevelopmentPool": "c5045648cbd3d19bc563d7b28312e67779d67c0d4e49bfebef9f25335f0629f7",
    "Training": "00ecdc09e1e0eda155b857023eb748e2995928ef7933aeeaa8d32439a62f47d2",
    "Validation": "d6ef4031d278e3f38bb2c7d5e121169851bf39fa6bf55e5f313a431a91c52589",
}
TASKS = ("Category", "Severity", "Routing")
CATEGORIES = ("Academic", "Administrative", "Finance", "Infrastructure", "Technical")
SEVERITIES = ("Low", "Medium", "High", "Urgent")
DEPARTMENTS = ("Canteen", "Department Head", "Finance", "IT", "Library",
               "Maintenance", "Proctorial", "Registrar", "Student Welfare", "Transport & Parking")
SOFTWARE = {"torch": "2.11.0+cu128", "transformers": "4.57.0",
            "accelerate": "1.16.0", "scikit-learn": "1.9.1", "joblib": "1.6.0"}


@dataclass(frozen=True)
class TaskSpec:
    task: str
    name: str
    labels: tuple
    threshold: float | None
    ranks: int
    device: str
    precision: str
    maximumTokens: int | None
    padding: str

    def configuration(self):
        return dict(labels=list(self.labels), threshold=self.threshold, ranks=self.ranks,
                    device=self.device, precision=self.precision, maximumTokens=self.maximumTokens,
                    padding=self.padding, staffConfirmationRequired=True,
                    calibratedScores=False, runtimeRevision=1)


SPECS = {
    "Category": TaskSpec("Category", "WeightedDistilBERT-cpu-INT8-Dynamic", CATEGORIES,
                         None, 1, "cpu", "DynamicINT8", 128, "None"),
    "Severity": TaskSpec("Severity", "WeightedTFIDFLogistic", SEVERITIES,
                         .40, 1, "cpu", "ScikitLearn", None, "NotApplicable"),
    "Routing": TaskSpec("Routing", "WeightedDistilBERT-cuda-FP16-Fixed128", DEPARTMENTS,
                        .20, 3, "cuda", "FP16Autocast", 128, "Fixed128"),
}


class ModelUnavailable(RuntimeError):
    """A model cannot be loaded or verified; no recommendation is fabricated."""


def checksum(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False)


def fingerprint(files):
    return hashlib.sha256(canonical(files).encode("utf-8")).hexdigest()


def folderHashes(folder):
    folder = Path(folder)
    if not folder.is_dir() or folder.is_symlink():
        raise ModelUnavailable("Missing or linked checkpoint folder")
    result = {}
    for path in sorted(folder.rglob("*")):
        if path.is_symlink():
            raise ModelUnavailable("Linked checkpoint asset refused")
        if path.is_file():
            result[path.relative_to(folder).as_posix()] = checksum(path)
    if not result:
        raise ModelUnavailable("Empty checkpoint folder")
    return result


def verifyPinned(task, files):
    if task == "Category":
        if files.get("model.safetensors") != CATEGORY_WEIGHT:
            raise ModelUnavailable("Frozen category weight mismatch")
        if not {"config.json", "tokenizer_config.json", "tokenizer.json", "vocab.txt"}.issubset(files):
            raise ModelUnavailable("Category tokenizer or configuration missing")
    elif task == "Routing":
        if files != ROUTING_FILES:
            raise ModelUnavailable("Frozen routing checkpoint mismatch")
    elif task == "Severity":
        if set(files) != {"SeverityPipeline.joblib"}:
            raise ModelUnavailable("Unexpected severity artifact inventory")
    else:
        raise ValueError("Unknown model task")


def taskEntry(task, files):
    verifyPinned(task, files)
    spec = SPECS[task]
    if not files or any(not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value)
                        for value in files.values()):
        raise ModelUnavailable("Invalid artifact hashes")
    return dict(name=spec.name, artifactFingerprint=fingerprint(files),
                configuration=spec.configuration(), files=files)


class Registry:
    """Verify the manifest and local files; cache models only in the service."""
    def __init__(self, root=ROOT):
        self.root = Path(root)
        try:
            manifest = json.loads((self.root / MANIFEST).read_text(encoding="utf-8"))
            if (manifest["schemaVersion"] != 1 or manifest["sourceHashes"] != SOURCE_HASHES
                    or manifest["software"] != SOFTWARE or set(manifest["tasks"]) != set(TASKS)):
                raise ModelUnavailable("Registry format or frozen configuration mismatch")
            self.entries = manifest["tasks"]
            for task, entry in self.entries.items():
                if entry != taskEntry(task, entry["files"]):
                    raise ModelUnavailable("Registry entry mismatch")
        except (OSError, KeyError, TypeError, ValueError) as exc:
            raise ModelUnavailable("Local registry missing or invalid") from exc

    def entry(self, task):
        # Independent copy prevents mutation of immutable version metadata.
        return json.loads(canonical(self.entries[task]))

    def verify(self, task):
        if task == "Category":
            location = self.root / CATEGORY_DIR
            observed = folderHashes(location)
        elif task == "Routing":
            location = self.root / ROUTING_DIR
            observed = folderHashes(location)
        elif task == "Severity":
            location = self.root / SEVERITY_FILE
            if location.is_symlink():
                raise ModelUnavailable("Linked severity artifact refused")
            observed = {location.name: checksum(location)}
        else:
            raise ValueError("Unknown model task")
        verifyPinned(task, observed)
        if observed != self.entries[task]["files"]:
            raise ModelUnavailable("Local artifact checksum mismatch")
        return location
