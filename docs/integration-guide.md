# Shared-repository integration guide

InstanceLab is developed and reviewed in its personal repository first. The
shared class repository remains read only until the completed module is brought
in through a focused feature branch and pull request.

## Recommended destination

The shared repository currently has no root Python dependency or packaging
configuration. Preserve that boundary by adding InstanceLab as a self-contained
tool:

```text
street-cleaning-optimization/
├── data/
├── clipp/
├── tools/
│   └── instancelab/
│       ├── app.py
│       ├── pyproject.toml
│       ├── src/instancelab/
│       ├── tests/
│       └── docs/
└── ...
```

The repository-specific code stays in
`src/instancelab/adapters/shared_repository.py`. Parsing, validation, feature
extraction, PCA and diagnostics remain independent of the shared repository.

When launched from the shared repository or from a nested `tools/instancelab`
directory, InstanceLab can detect the nearest parent containing `data/input`.
`CLIPP_SHARED_REPO` remains an explicit override.

## Behaviour when instances change

- Synthetic files matching `data/input/syntetic_generated/instance_*.txt` and
  real files matching `data/input/real_instances/*/instance.txt` are discovered
  dynamically. There is no fixed expected instance count.
- A lightweight fingerprint uses relative path, file size and modification time.
  Adding, removing or editing a recognized file invalidates the cached analysis
  on the next Streamlit rerun. The Reload button forces an immediate rerun.
- Every discovered file is parsed and semantically validated.
- Valid reference instances are re-analysed together. PCA is intentionally
  re-fitted because the reference dataset changed, so existing point positions
  and explained variance may also change.
- Invalid files are excluded explicitly and displayed with their validation
  reason. They are also recorded in the reproducibility JSON report.
- An uploaded one-off instance behaves differently: it is projected onto the
  existing fitted axes and does not change the reference PCA.

## Pull-request process

1. Create or link a shared-repository issue with scope and acceptance criteria.
2. Create `feature/instance-lab` from the latest shared `main`.
3. Copy only the reviewed InstanceLab module into `tools/instancelab`.
4. Re-run unit tests and read-only integration tests against the shared branch's
   current `data/input` collection.
5. Document exact setup, test and Streamlit commands in the shared README.
6. Confirm no virtual environment, cache, downloaded CSV, local path or generated
   analysis output is staged.
7. Push the feature branch and open a draft pull request targeting `main`.
8. Request administrator review. Do not self-merge or push directly to `main`.

The integration PR should not refactor the shared parser or solver code unless a
separate reviewed issue requires it. Keeping the first PR additive makes review
and rollback safer.
