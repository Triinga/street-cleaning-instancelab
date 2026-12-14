# Instance sets, run outcomes and data provenance

This document describes how InstanceLab reads every instance set and every
published algorithm run of the shared class repository, how it decides what a
number means, and how disagreements between sources are reported.

## Instance sets

The class repository stores several generations of the same problem. Their
conventions are declared in one table,
`instancelab.adapters.instance_sets.INSTANCE_SETS`:

| Set id | Input | Solutions | Display name |
|---|---|---|---|
| `synthetic` | `syntetic_generated/instance_*.txt` | `output/<algorithm>/<name>_solution.txt` | `instance_A` |
| `real` | `real_instances/<City>/instance.txt` | `output/<algorithm>/<City>_instance_solution.txt` | `Presheva` |
| `realistic` | `realistic_instances/<City>/instance.txt` | `output/realistic_instances/<algorithm>/…` | `realistic/Presheva` |
| `hardened` | `hardened_instances/<City>/instance.txt` | `output/hardened_instances/<algorithm>/…` | `hardened/Presheva` |
| `hardened_synthetic` | `hardened_instances/synthetic/instance_*.txt` | `output/hardened_instances/synthetic/<algorithm>/…` | `hardened/instance_A` |

The two original sets keep their historical names, so earlier exports and the
timing file stay valid. Every instance also has a **network**: the city or
synthetic base name shared by all of its variants. The dashboard uses it to
draw the path of one network through successive variants, and later
evaluations can use it to hold out whole networks.

A new set is a new row in the table. Until it is added, any instance-like file
under `data/input` that no set describes is listed as *unrecognized* in the
Data provenance tab, so new class data cannot be silently left out. Result
folders that look like algorithms but belong to no set (currently `*_8h`) are
listed with the reason they are excluded.

## Two kinds of evidence

| Evidence | Where | What InstanceLab can check |
|---|---|---|
| `verified` | solution files under `data/output` | Everything: InstanceLab validates the routes against the current instance and re-computes the score. |
| `reported` | run-log CSV files written by the classmates who ran the solvers | Nothing: status, score and seconds are taken as published. |

Solution files exist only for some algorithms, while the logs cover every
algorithm and also record timeouts, failures and run times. Both are needed.

Run logs are discovered automatically: every CSV under `data/input` or
`data/output` with an `algorithm`, a `status` and an `instance` or `city`
column. Instance names are mapped as follows:

- a value with a path (`real_instances/Sydney/instance.txt`) names its file;
- a bare value (`Sydney`, `Sydney_instance`, `instance_A`) is resolved inside
  the set whose log folder holds the CSV (`InstanceSet.log_locations`);
- a bare value in a folder that belongs to no set is not guessed: the log is
  reported as not used.

Algorithm names are normalized (`dp-simple` and `dp_simple` are the same).
Within one log, the latest dated row wins. Statuses other than `VALID`,
`INVALID`, `FAILED` and `TIMEOUT` become `FAILED` with the original status in
the note.

## One outcome per run

For each (instance, algorithm) pair:

1. A **verified solution file decides** status and score. A valid file is
   `VALID`; a file that fails validation is `INVALID`, whatever a log says.
2. Without a file, the **reported** status is used, preferring a log with a
   documented time cap (the class evaluation, 15 minutes per run), then the
   remaining logs in path order.
3. Seconds come from a log row whose score matches the verified score.
4. A pair with no file and no log row is `MISSING`: not run or not published,
   which is different from a failed run.

## Conflicts

Every disagreement is reported instead of being resolved silently:

| Kind | Severity | Meaning |
|---|---|---|
| `score_mismatch` | error | A log reports a different score than the solution file (or another log). |
| `published_solution_invalid` | error | The published solution is invalid for the current instance file, but a log reports it valid. Usually the instance changed after the run. |
| `above_upper_bound` | error | A score exceeds a published provable upper bound. |
| `status_differs` | info | For example one run timed out under the 15-minute cap while another published a solution. |

Logs do not record which version of an instance file they were run on, so a
*reported* run on an instance that changed later cannot be detected as stale.
Only verified runs are guaranteed to belong to the current files.

## Comparable performance measures

Raw scores cannot be compared across sets: the hardened instances cap every
solver at about 0.48, while the original cities reach 1.0. InstanceLab
therefore measures each valid run relative to its instance:

- `rel_best = score / best valid score on the instance`;
- `rel_bound = score / upper_bound`, where a class log published a provable
  bound (the `upper_bound` column of the dp-simple logs);
- `good = score ≥ (1 − ε) · best`, with ε = 1% by default (sidebar slider).

Per instance it reports how many attempted algorithms are near the best
(`near_best_count`, `near_best_share`). A share close to 1 means the
instance does not separate the algorithms by score, whatever its absolute
score level; a low share means it does.

These measures describe the published runs. `rel_best` is relative to the
best *published* solution, which is optimal only where `rel_bound` is 1.

## Cache

Validation results, features and solution scores are cached in
`.instancelab-cache/analysis.json` inside InstanceLab (set `INSTANCELAB_CACHE`
to move it). Entries are keyed by the SHA-256 of the file contents, so an
edited instance or solution is always re-analysed. On the class data the
first load takes about a minute and a cached reload under a second. The cache
is never written to the shared repository, and deleting it only costs time.

## Findings on the class data (14 December 2026)

Running this layer on `IKS-Master-2026-27/street-cleaning-optimization`
(`main` at `c75cf7e`) gives 40 discovered instances in five sets, 39 valid,
11 algorithms and 429 run outcomes. It also surfaced the following, which
should be confirmed with the class:

1. **The original synthetic instances A–E were changed in place.** Commit
   `6949c15` ("Add hardened instances") lowered `T` in
   `syntetic_generated/instance_A–E.txt` (for example A: 52,452 → 26,226;
   E: 225,514 → 86,400), although the hardened README says A–E were not
   changed. Instance A is now infeasible (four mandatory streets cannot be
   reached and left within `T`), and all 28 published solutions for B–E
   exceed the new limit. The runs in `results_original_instances.csv` for A–E
   were made before the change.
2. **Greedy scores are not reproducible.** Ten published solutions score
   differently from the class evaluation log; nine of them are greedy, as the
   earlier timing work also found (the others are beam search on Ljubljana and
   dp-memo on realistic Presheva).
3. **The hardened instances are solved to optimality.** On all 15 hardened
   instances the best published score equals the provable upper bound
   (`rel_bound = 1`, except hardened `instance_E` at 0.989). Their low scores
   come from the cap built into the instances, not from solver weakness.
4. `output/hardened_instances/syntetic_generated/results.csv` names instances
   without a path in a folder that belongs to no set; its FAILED rows are not
   used.
