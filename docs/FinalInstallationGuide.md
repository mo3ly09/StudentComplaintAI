# Final installation and operation guide

StudentComplaintAI | Mohammed Aly | 6500CSQR | Local research prototype

## 1. Scope and prerequisites

Use Windows PowerShell in the Git repository root. The verified target was the existing Windows laptop, Python 3.11.9, SQLite 3.45.1 (the database implementation requires at least 3.38), NVIDIA GeForce RTX 5060 Laptop GPU and the approved environment below.

| Dependency | Verified version |
| --- | --- |
| Python | 3.11.9 |
| PyTorch | 2.11.0+cu128 |
| Transformers | 4.57.0 |
| Accelerate | 1.16.0 |
| scikit-learn | 1.9.1 |
| joblib | 1.6.0 |
| Flask | 3.1.3 |
| Werkzeug | 3.1.9 |

The research dependencies are pinned in [requirements.txt](../requirements.txt). The web dependencies are additionally stated above. The model integration checks the exact runtime versions and approved artifacts. The CUDA-specific PyTorch wheel must be restored from the trusted original environment or compatible trusted package source, not silently replaced by a CPU or newer build. Fresh remote-machine installation was not verified by the final test report.

## 2. Existing verified installation (recommended)

From the existing project, with Python and model files preserved:

```powershell
Set-Location "C:\Path\To\StudentComplaintAI"
.\.venv\Scripts\Activate.ps1
git status
python --version
python -m pip check
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"
```

Replace the example path with your actual project location. If the virtual environment cannot be activated, run the existing `.venv\Scripts\python.exe` directly for Python commands. Do not regenerate the virtual environment or upgrade packages on the verified machine without a reason.

To inspect the exact approved runtime versions:

```powershell
python -c "from importlib.metadata import version; from application.ModelRegistry import SOFTWARE; print({p: version(p) for p in [*SOFTWARE, 'Flask', 'Werkzeug']})"
```

## 3. Private files: restore, never publish

On the working machine, these paths are required for all real model recommendations:

```text
models/
  distilbert/classWeightedSeed42/final/
  routing/distilbertSeed42/FixedDevelopmentSplitFold0WeightedDistilBERT/final/
  application/ModelRegistry.json
  application/SeverityPipeline.joblib
```

Each transformer directory requires its entire original approved file inventory, not just the weight file. Restore the named files from a trusted private backup of the verified local project. Copy the registry and severity pipeline together with the matching checkpoints. The model registry verifies file hashes and serving configurations; fingerprints are pinned by the workflow. Never load a downloaded or untrusted joblib artifact. Do not edit the registry, fingerprint constants or model weights to bypass a failed integrity check.

The local application database resides at:

```text
data/application/StudentComplaintAI.sqlite3
```

It is not part of the source-only clone. Preserve and back up this file privately with the server stopped; retain any SQLite sidecars consistently if present (prefer a verified SQLite backup). A fresh demonstration can instead use a new empty synthetic database. The research datasets and prior hold-out splits are not needed to *serve* approved, already-prepared artifacts. They are required only for appropriate research workflows and must remain private.

Check the repository privacy rules before running:

```powershell
git check-ignore models/application/ModelRegistry.json models/application/SeverityPipeline.joblib data/application/StudentComplaintAI.sqlite3
git ls-files -- models data/processed data/application
```

The first command should list all three paths. The second should print nothing in the verified checkout. Do not force-add ignored files.

## 4. Fresh source checkout (only if necessary)

The repository provides source code and aggregate research/verification evidence, not the private model bundle. Use an authorised GitHub account if the repository requires one.

```powershell
git clone https://github.com/AAlyZeroDay404/StudentComplaintAI.git
Set-Location StudentComplaintAI
py -3.11 --version
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version
```

Confirm the chosen interpreter is Python 3.11.9 before installing. Restore the trusted exact CUDA build of PyTorch first. Once the matching build is installed and recognised, install the existing research pins and verified web packages:

```powershell
python -m pip install -r requirements.txt
python -m pip install Flask==3.1.3 Werkzeug==3.1.9
python -m pip check
```

Stop and inspect any dependency resolution or CUDA error rather than replacing packages ad hoc. The exact historical package availability and clean installation on another computer have not been independently checked. Restore the approved model bundle as described above.

**Do not run `application.PrepareModels` in the final checkout just because files are missing.** Its original preparation step deliberately refuses existing preparation output and changes to frozen research evidence; the final checkout already contains subsequent reports. Restore approved artifacts from backup first. If restoration is impossible, consult the model integration foundation and reconstruct in a separate reviewed research workspace, preserving the original evidence and verifying fingerprints before serving.

## 5. Initialise or migrate the application database

Do this only if appropriate, with the web server stopped.

- Existing schema v2 database: no seeding or migration necessary.
- Existing schema v1 database: `python -m application.Database --migrate` creates a private verified backup and upgrades forward to v2.
- Completely fresh database: `python -m application.Database --seed` creates schema v2 and four disabled demo identities plus three invented legacy complaints. Seeding refuses a populated database.

Do not delete a database, reseed an existing database or overwrite its contents to solve a login problem.

For a fresh seeded database, provision the existing demonstration identities separately. The following commands prompt for a hidden password and confirmation; choose distinct demo passwords of 12–128 characters and keep them out of screenshots, files and Git.

```powershell
python -m application.Accounts demoStudentOne
python -m application.Accounts demoStudentTwo
python -m application.Accounts demoStaff
python -m application.Accounts demoAdmin
```

This local provisioning CLI can also rotate a seeded account's password when necessary; do not run all four commands on an existing installation simply to start it. The web account-management interface is the normal way to manage further demonstration accounts. The local recovery CLI is not subject to all web self-disable and active-assignment safeguards.

## 6. Start and stop

In the same activated PowerShell terminal:

```powershell
$env:STUDENTCOMPLAINTSECRET = (python -c "import secrets; print(secrets.token_hex(32))")
python -m application.WebApp
```

Open <http://127.0.0.1:5000/login>. Use the locally provisioned username and password. The server binds only to 127.0.0.1:5000 with debugging disabled. A new secret invalidates previous signed sessions; do not print or commit the value. Ctrl+C stops the web server.

First use of the actual AI pipelines can take longer than later requests because the models load and are verified on demand. Wait for the receipt rather than repeatedly clicking Submit.

## 7. Verify without modifying persistent records

Stop the web server. For repeat regression tests without actual model artifacts:

```powershell
python -m application.VerifyFinalSystem --unit-only
```

Expected total: 228 passing automated tests. This mode does not overwrite or regenerate final evidence. The normal command `python -m application.VerifyFinalSystem` performs broader real-model verification, but refuses to overwrite the existing final report. The committed report is already present after Step 47; keep it as historical evidence. A controlled repeat of the real-model report should use a separate verification checkout with the original report safely preserved and all required private artifacts restored, where the expected output path is unoccupied.

Read the committed results:

```powershell
$v = Get-Content results/finalSystem/FinalSystemVerification.json -Raw | ConvertFrom-Json
$v | Select-Object TotalAutomatedTestsPassed, RealModelJourneyPassed, ApprovedArtifactsUnchanged, PersistentAggregateStateUnchanged, TrackedPrivateFiles
$v.RealModelJourney | Select-Object SuccessfulModelInvocations, FinalStatuses
```

Expected: 228, True, True, True, False and six successful real model invocations.

## 8. Troubleshooting

| Symptom | Action |
| --- | --- |
| Missing STUDENTCOMPLAINTSECRET | Generate the secret in the same terminal before starting the app. |
| Invalid login | Check username, role, password and account active state. Use the authorised admin interface or deliberate seeded-account CLI recovery; do not delete the database. |
| AI recommendation unavailable | Confirm CUDA, frozen package versions, and matching artifact files. Staff can review manually when AI is unavailable; never invent suggestions or change approved thresholds. |
| Version 1 database refused | Stop server, follow the explicit account-audit migration instructions and preserve its backup. |
| Existing verification report | Run the unit-only mode for regression; never discard historical evidence. |
| Port 5000 occupied | Stop the previous local application instance; do not expose the development server externally. |
| Legacy Submitted fixture | Seeded examples predate model integration; submit a new invented complaint for the integrated journey. The UI has no general recovery control for interrupted Submitted records. |

## 9. Local-use restrictions

This is a single-process research prototype, not a production deployment. It uses local HTTP, a process-local login attempt limiter, signed sessions and a private SQLite file. Moving it to a live institution would require separate approval, HTTPS deployment, secure operational session/rate-limit controls, tighter authorisation, retention procedures, operational testing and responsible AI review.

**Repository sources:** [Model integration foundation](ModelIntegrationFoundation.md), [database foundation](DatabaseFoundation.md), [account audit foundation](AccountAuditFoundation.md), [final verification report](../results/finalSystem/FinalSystemVerification.json), [ModelRegistry.py](../application/ModelRegistry.py) and [WebApp.py](../application/WebApp.py).
