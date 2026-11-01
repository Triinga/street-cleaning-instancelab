# street-cleaning-instancelab

Instance Space Analysis foundations for CLIPP street-cleaning optimization
instances. The project currently contains a canonical data model, a standalone
CLIPP reader, semantic validation, deterministic feature extraction, instance
comparison and automated tests. Dashboard and PCA work remain intentionally
deferred to later milestones.

## Requirements

- Python 3.11+
- No third-party runtime dependency for the core and feature milestones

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

The current feature set describes five defensible aspects of an instance:

- problem size and resource budget;
- graph sparsity, directionality and degree variation;
- mandatory, optional and connector street composition;
- service length, travel time and requirement distributions;
- fleet composition, workload and capability coverage.

Raw counts preserve scale, while ratios and coefficients of variation support
comparison between differently sized networks. Extraction validates every
instance first and runs in `O(N + M + C)` time with `O(N)` auxiliary memory, which
keeps it compatible with the largest class instance.

These are instance characteristics, not algorithm-performance claims. Future
2D PCA will be documented as an unsupervised feature-space projection, not as
the supervised PILOT projection or the complete Instance Space Analysis
methodology. Algorithm footprints will require adequate performance data.

The complete formulas and interpretation rules are recorded in
[`docs/feature-catalog.md`](docs/feature-catalog.md). The ordered definitions
are also available programmatically through `instancelab.FEATURE_DEFINITIONS`.
