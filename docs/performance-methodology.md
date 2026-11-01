# Algorithm-score analysis methodology

## Available result sets

The current shared repository contains complete stored solution sets for two
algorithms across all 15 reference instances:

- `greedy`
- `dp_simple`

InstanceLab reads these files without modifying them. Every route is parsed,
checked for legal traversal, depot return, route-time limit, cleaning capability
and mandatory-street coverage before its score enters the analysis.

Algorithm folders are discovered dynamically under `data/output`. A result set
enters the comparison only when it contains one valid solution for every current
reference instance. Incomplete sets are reported and excluded, preventing a
partial experiment from biasing the comparison. For example, the current
`dp_simple_8h` folder is detected but excluded because it covers only part of
the reference collection and represents a different experiment configuration.

## Score

The shared project's official objective is recalculated as:

```text
score = alpha * coverage + (1 - alpha) * efficiency
```

Coverage is cleaned eligible length divided by total eligible length. Efficiency
penalizes cleaning-capacity waste using the same normalization as the shared
scorer. Scores, coverage and efficiency are bounded between zero and one.

## Analysis shown

- per-instance algorithm scores and winner;
- mean, minimum and maximum score per algorithm;
- the number of instances on which each algorithm obtains the best score;
- algorithm score over the existing 2D PCA feature projection;
- Pearson correlation between each selected standardized characteristic and
  each algorithm's score.

The PCA axes remain feature-only and are not re-fitted using algorithm scores.
The score overlay therefore shows performance over the established structural
map rather than silently converting it into a supervised projection.

## Limits

- There are only 15 instances and two complete algorithm result sets.
- `dp_simple` has a higher stored score on every current instance. There is no
  contrasting winner region for statistically meaningful algorithm footprints.
- Committed solution files do not contain comparable execution times. Runtime
  relationships are not displayed or reconstructed.
- Pearson correlations are descriptive and do not establish causation or
  out-of-sample predictive accuracy.
- The synthetic and real instance groups differ structurally, while all current
  real-instance `dp_simple` scores equal one. The group split may therefore
  explain part of a feature-score correlation; correlations must not be read as
  isolated causal effects.
- Full supervised ISA, performance prediction and algorithm footprints remain
  deferred until more diverse algorithm outcomes and repeated benchmark timing
  data are available.
