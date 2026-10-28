# street-cleaning-instancelab

Instance Space Analysis foundations for CLIPP street-cleaning optimization
instances. The current milestone contains the canonical data model, a standalone
CLIPP reader, semantic validation and automated tests. Dashboard and PCA work
are intentionally deferred to later milestones.

## Requirements

- Python 3.11+
- No third-party runtime dependency for the ISA core milestone

## Setup and unit tests

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
python -m unittest discover -s tests -v
```

## Tests against the shared class repository

The shared repository is only read. Point the integration test at an existing
checkout; test outputs are not written there.

```powershell
$env:CLIPP_SHARED_REPO = "C:\path\to\street-cleaning-optimization"
python -m unittest tests.test_shared_instances -v
```

To execute the complete suite with shared instances enabled:

```powershell
$env:CLIPP_SHARED_REPO = "C:\path\to\street-cleaning-optimization"
python -m unittest discover -s tests -v
```

## Current scientific scope

This milestone establishes reliable instance loading and validation. Future
2D PCA will be documented as a feature-space projection, not as the supervised
PILOT projection or the complete Instance Space Analysis methodology.
