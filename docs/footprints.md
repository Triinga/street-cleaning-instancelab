# Performance targets, footprints and the MATILDA export

This is the first part of milestone 2 in the [roadmap](roadmap.md): linking
the instance space to algorithm performance.

## What counts as good

A footprint needs a yes/no label for every (instance, algorithm) pair. On the
class data the dynamic-programming solvers tie near the best score on almost
every instance, so a single score threshold separates little. InstanceLab
therefore offers three targets (`instancelab.targets`):

| Target | Good means | What it shows on the class data |
|---|---|---|
| `near_best` | valid and within ε (default 1%) of the best published score on the instance | which solvers reach the best quality; separates beam search, divide-and-conquer and greedy-lookahead from the DP solvers |
| `finished` | produced a valid solution (not a timeout, failure or invalid solution) | reliability under the 15-minute cap; separates bidirectional, greedy-lookahead and beam search |
| `fast_near_best` | near-best and at most `speed_factor` (default 2) times slower than the fastest near-best run on the instance, or one second slower, whichever is larger | quality at low cost among the solvers that tie |

A label is *unknown* when the pair was never run, or when a near-best run has
no recorded time. Unknown labels are left out of footprints, never counted as
failures. Run times come from different machines and logs, so
`fast_near_best` is the least precise target.

## Footprints

`instancelab.footprints.build_footprint` follows the footprint idea of ISA in
a simplified, dependency-free form:

1. Delaunay-triangulate the instances where the algorithm is good;
2. drop triangles with an edge longer than `max_edge` × the diameter of the
   space (default 0.3), so distant good instances are not joined across
   regions where the algorithm was never observed;
3. drop triangles whose purity (good instances among all labelled instances
   inside or on the triangle) is below `min_purity` (default 0.55, ISA's
   default).

Reported measures:

| Measure | Definition |
|---|---|
| area | footprint area / area of the convex hull of all labelled instances |
| density | (instances inside / labelled instances) / area; 1 = as dense as the space |
| purity | good instances inside / instances inside |
| coverage | good instances inside / good instances |

The dashboard's **Footprints** tab shows these measures for every algorithm
and draws one footprint on the map; both thresholds and the speed factor can
be changed there.

Footprints can be drawn on the unsupervised PCA or on the performance-aware
PILOT projection (below). Area and density are relative to the space they are
drawn in, so compare them between algorithms on one projection, not between
projections: on the class data a few outlying instances stretch the PILOT
space, which makes every footprint area there small. With 39 instances from
15 road networks, footprints describe where the published runs were good;
they are not predictions for new instances.

## Which characteristics go with good performance

`instancelab.explain` answers this for one target in two ways:

- **Feature AUC** (descriptive): the chance that an instance where the
  algorithm is good has a higher feature value than one where it is not.
  0.5 means no separation; values near 1 or 0 mean a strong relationship.
- **Prediction on held-out road networks** (validation): a small
  L2-regularized logistic regression per algorithm, evaluated by
  *leave-one-network-out*. All variants of one city (real, realistic,
  hardened) or of one synthetic base are held out together, because they share
  most of their structure; holding out single instances would leak. The
  baseline always predicts the majority class (balanced accuracy 0.5).
  Algorithms with fewer than three good or three not-good instances are not
  modelled.

On the class data (near-best target), the held-out balanced accuracy is
0.63–0.89 for the six algorithms that can be modelled, against 0.5 for the
baseline. For the *finished* target, the four synthetic instances B–E are
"not finished" for most solvers only because their published solutions
became invalid when the class lowered `T` (see `run-outcomes.md`), so the
features explain those cases trivially through time pressure. This is a
property of the data, not of the solvers.

## Performance-aware projection (simplified PILOT)

PILOT is the projection of Instance Space Analysis (Muñoz et al., Machine
Learning 107, 2018). It chooses two axes, a linear function of the
standardized features, that reconstruct both the features and the algorithm
performance as well as possible. InstanceLab solves this objective in closed
form (`instancelab.pilot.fit_pilot`): it is reduced-rank regression of
[features, performance] on the features, so the optimum is the least-squares
fit followed by its two leading singular directions. The original PILOT uses
a numerical optimizer from random starts; the analytic version reaches the
optimum of the same unweighted objective deterministically.

Performance is the score relative to the best on the instance (0 for a
timeout, failure or invalid solution), z-scored per algorithm; algorithms with
constant performance carry no information and are left out.

The Explanations tab compares both projections by how much of each block a
linear map from the 2D coordinates recovers. On the class data:

| Projection | Feature R² | Performance R² |
|---|---:|---:|
| PCA | 0.66 | 0.26 |
| PILOT | 0.51 | 0.67 |

PCA keeps more feature variance; PILOT gives up some of it to explain
two and a half times as much of the performance variation.

## MATILDA / ISA toolkit export

```powershell
python -m instancelab.matilda --shared-repo "C:\path\to\street-cleaning-optimization" --output metadata.csv
```

The same file can be downloaded from the Footprints tab. It contains:

- `Instances` and `Source` (the instance set);
- `feature_<name>` for all 26 characteristics;
- `algo_<name>`: the score relative to the best published score on the
  instance (higher is better); a timeout, failure or invalid solution is 0.
  An algorithm with an unpublished pair is left out and named in the output.

To reproduce `near_best` in the official toolkit, treat performance as
higher-is-better and use a *relative* good-performance threshold of 1%. The
exact option names depend on the toolkit version (in the MATLAB toolkit they
are the `perf` options in `options.json`); check them against its
documentation before running.
