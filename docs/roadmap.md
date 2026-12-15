# Roadmap: from feature space to Instance Space Analysis

InstanceLab started as the first half of Instance Space Analysis (ISA):
validated instance characteristics and a 2D feature-space projection. The
roadmap adds the second half, which links the instance space to algorithm
performance, using the class's own instance sets and solvers.

## Milestone 1: the whole class dataset (done)

- Every registered instance set is discovered from a declarative registry;
  unregistered instance folders and excluded result folders are reported.
- Every published run of every algorithm becomes one outcome (`VALID`,
  `INVALID`, `FAILED`, `TIMEOUT` or `MISSING`) with its evidence level
  (`verified` solution file or `reported` log row) and its source.
- Disagreements between solution files and logs are reported as conflicts.
- Performance is measured relative to the instance (`rel_best`, `rel_bound`,
  near-best within ε), so sets with different score ceilings are comparable.
- Dashboard: instance-set filter, network paths through variants, colouring by
  near-best share, a run-outcome matrix and a data-provenance tab.
- Validation, features and scores are cached by file content.

Details: [`run-outcomes.md`](run-outcomes.md).

## Milestone 2: linking features to performance

Done ([`footprints.md`](footprints.md)):

- Three definitions of good performance: near-best score, finished with a
  valid solution, and near-best and fast.
- Algorithm footprints on the 2D space with area, density, purity and
  coverage.
- Export in MATILDA `metadata.csv` format for the official ISA toolkit.
- Feature-performance relationships: feature AUC per algorithm and a
  logistic model evaluated by holding out whole road networks.
- A performance-aware projection (analytic simplified PILOT) next to the
  unsupervised PCA, with footprints on both.

## Milestone 3: checking a new instance (done)

Done ([`recommendation.md`](recommendation.md)):

- Upload a CLIPP instance: validate it, place it on the PILOT map, recommend
  an algorithm with its estimated chance of being good, show the most similar
  reference instances, and warn when it lies far from every known instance.
- Recommendations are evaluated by holding out whole road networks, because
  the real, realistic and hardened variants of one city are not independent,
  and compared with always choosing the algorithm with the best track record.
