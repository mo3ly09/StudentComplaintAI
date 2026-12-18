# StudentComplaintAI

**An AI-Based System for Automated Classification and Prioritisation of Student Complaints**

A local, human-in-the-loop research prototype that assists staff with classifying, prioritising and routing invented university complaint descriptions. Students can track their own complaints, staff can confirm or override AI recommendations, and administrators can manage demonstration accounts.

| Project information | Details |
| --- | --- |
| Student | Mohammed Aly |
| Module | 6500CSQR — Final Year Project |
| Supervisor | Dr. Hafeez Ur Rehman |
| Institution | Oryx University in partnership with Liverpool John Moores University |
| Academic year | 2026–2027 |
| Implementation evidence | Final system verification committed as `e87ce04` |

> **Research prototype only.** Use synthetic complaints and demonstration accounts. This application is not a live university complaint service. AI recommendations are advisory; authorised human confirmation is required for every assessment.

## Objectives and delivered capabilities

The project investigates NLP models (BERT, DistilBERT and ALBERT), classification accuracy, computational efficiency, model optimisation and compression, a separate severity assessment, and departmental routing. The application integrates the selected inference pipelines with a web-based complaint submission, staff review and tracking workflow.

- Student: sign in, submit a fictional complaint, receive a reference, and track confirmed assessment, status and public updates.
- Staff: filter complaints, inspect ranked AI recommendations and model provenance, independently confirm or override decisions, assign and manage a complaint, and audit its history.
- Administrator: view aggregate metrics, create or manage accounts, reset credentials, disable/reactivate accounts and search account audit records.
- Data: SQLite schema v2, immutable model and audit records under normal schema-enforced operation, private local application storage.
- Verification: isolated synthetic automated tests and a real-model end-to-end HTTP test-client journey.

## Selected AI pipelines

| Task | Selected pipeline | Serving policy |
| --- | --- | --- |
| Category | Class-weighted DistilBERT | CPU dynamic INT8, 128 tokens, one suggestion, no validated confidence threshold |
| Severity | Weighted TF-IDF logistic regression | CPU, one suggestion, additional review flag below 0.40 |
| Department routing | Weighted DistilBERT | CUDA FP16 autocast, fixed 128-token padding, top three suggestions, additional review flag below 0.20 |

The implemented category vocabulary is **Academic, Administrative, Finance, Infrastructure and Technical**, rather than the broader eight-category taxonomy in the initial proposal. Severity labels are Low, Medium, High and Urgent. Routing uses ten model-supported department labels. Scores are not calibrated probabilities of correctness.

## Architecture

```mermaid
flowchart TD
    A[Student portal] --> B[Flask authentication and routes]
    B --> C[Complaint workflow service]
    C --> D[(Local SQLite database)]
    C --> E[Approved model registry]
    E --> F[Category: DistilBERT INT8]
    E --> G[Severity: TF-IDF logistic regression]
    E --> H[Routing: DistilBERT FP16]
    F --> C
    G --> C
    H --> C
    I[Staff workspace] --> B
    B --> J[Staff decision and lifecycle services]
    J --> D
    K[Administrator workspace] --> B
    B --> L[Account administration service]
    L --> D
```

The complaint is saved before inference. The three task outcomes and their suggestions are stored separately from human-confirmed decisions. Staff can process a Pending Review complaint even if the model tasks are unavailable. Lifecycle actions and updates are recorded with corresponding audit events.

## Verification evidence

The committed [final system verification report](results/finalSystem/FinalSystemVerification.json) records **228 of 228 automated tests passed** and **six successful real model invocations** across two invented complaints. Both complaints were closed through the integrated workflow; reopening, manual overrides, student isolation, session invalidation and account audit were also checked. The approved model fingerprints and persistent database aggregate state were unchanged.

These results demonstrate local functional integration. They are not model accuracy, a real-user study, certification of accessibility/security or production-readiness evidence.

## Quick start (existing verified environment)

Open PowerShell in the repository root with the existing virtual environment activated:

```powershell
.\.venv\Scripts\Activate.ps1
$env:STUDENTCOMPLAINTSECRET = (python -c "import secrets; print(secrets.token_hex(32))")
python -m application.WebApp
```

Open <http://127.0.0.1:5000/login> and sign in using a locally provisioned demonstration account. Stop with Ctrl+C. The app is intentionally loopback-only. A fresh secret invalidates earlier signed sessions.

**A source-only clone does not contain private datasets, fitted models, local accounts or the application database.** See the installation guide for restoration, safe demo setup and runtime checks. Do not retrain or change thresholds to make a demonstration work.

## Documentation

- [Installation and operation](docs/FinalInstallationGuide.md)
- [Student, staff and administrator user guide](docs/FinalUserGuide.md)
- [Technical architecture, verification and limitations](docs/FinalTechnicalOverview.md)
- [Model integration and preparation](docs/ModelIntegrationFoundation.md)
- [Final system verification procedure](docs/FinalSystemVerification.md)
- [Account audit migration and verification](docs/AccountAuditFoundation.md)

## Dataset and ethics

The initial approved primary dataset was University Students Complaints Dataset, Md. Al Amin (2026), as recorded in the initial project README, with CC BY 4.0 licence noted there: [dataset source](https://huggingface.co/datasets/alaminxpro/university-students-complaints).

The project uses secondary data for research, with screening and exclusion of unnecessary identifying information. The demonstration uses invented complaints only. Neither local datasets, trained checkpoints, joblib artifacts, credentials, local SQLite records nor raw evidence should be uploaded to GitHub. Any research-data access, usage or future live deployment remains subject to the applicable dataset terms, ethics requirements and institutional authorisation.

## Reproducibility and limits

The evaluated environment used Python 3.11.9, PyTorch 2.11.0+cu128, Transformers 4.57.0, scikit-learn 1.9.1, Flask 3.1.3 and an NVIDIA GeForce RTX 5060 Laptop GPU. The routing adapter requires CUDA; unavailable models do not invent recommendations. The prototype is not a production incident-management system, does not offer a background recovery worker or real departmental access segmentation, and does not establish that automated classifications are correct for real students.

For the frozen development results and actual integration evidence, refer to the tracked JSON reports and technical overview rather than interpreting the test pass rate as predictive accuracy.
