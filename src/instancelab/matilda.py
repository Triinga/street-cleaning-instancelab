"""Export the class dataset as a MATILDA / ISA-toolkit ``metadata.csv``.

The Instance Space Analysis toolkit (github.com/andremun/InstanceSpace) and
the MATILDA platform read one table: an ``Instances`` column, an optional
``Source`` column, one ``feature_<name>`` column per characteristic and one
``algo_<name>`` column per algorithm. Exporting the same data lets the
official tools reproduce, and check, the analysis done in InstanceLab.

Performance is exported as the score relative to the best published score on
the instance (higher is better). A timeout, failure or invalid solution is
exported as 0. An algorithm with any unpublished (``MISSING``) pair is left out,
because the toolkit needs a value for every instance; the export reports it.

Command line::

    python -m instancelab.matilda --shared-repo PATH --output metadata.csv
"""

import argparse
import csv
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from .analysis import FeatureTable
from .outcomes import MISSING, VALID, OutcomeAnalysis

FAILED_PERFORMANCE = 0.0


@dataclass(frozen=True, slots=True)
class MatildaExport:
    header: tuple[str, ...]
    rows: tuple[tuple[object, ...], ...]
    algorithms: tuple[str, ...]
    left_out_algorithms: tuple[str, ...]

    def to_csv(self) -> str:
        buffer = io.StringIO()
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(self.header)
        for row in self.rows:
            writer.writerow("" if value is None else value for value in row)
        return buffer.getvalue()


def build_matilda_metadata(
    instance_names: Sequence[str],
    instance_sources: Sequence[str],
    table: FeatureTable,
    outcomes: OutcomeAnalysis,
) -> MatildaExport:
    """One row per instance with features and relative performance."""

    names = tuple(instance_names)
    if len(names) != len(table.values) or len(names) != len(instance_sources):
        raise ValueError("Instance names, sources and feature rows must align")
    missing_rows = [name for name in names if name not in outcomes.instances]
    if missing_rows:
        raise ValueError(f"No outcomes for instances: {missing_rows}")

    left_out = tuple(
        algorithm
        for algorithm in outcomes.algorithms
        if any(outcomes.cell(name, algorithm).status == MISSING for name in names)
    )
    algorithms = tuple(a for a in outcomes.algorithms if a not in left_out)
    header = (
        "Instances",
        "Source",
        *(f"feature_{name}" for name in table.feature_names),
        *(f"algo_{name}" for name in algorithms),
    )
    rows = []
    for name, source, features in zip(names, instance_sources, table.values, strict=True):
        performance = []
        for algorithm in algorithms:
            cell = outcomes.cell(name, algorithm)
            performance.append(cell.rel_best if cell.status == VALID else FAILED_PERFORMANCE)
        rows.append((name, source, *features, *performance))
    return MatildaExport(header, tuple(rows), algorithms, left_out)


def main(argv: list[str] | None = None) -> int:
    from .adapters.class_data import load_class_dataset
    from .adapters.instance_sets import SET_IDS
    from .cache import AnalysisCache
    from .outcomes import DEFAULT_GOOD_EPSILON, analyze_outcomes

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--shared-repo", required=True)
    parser.add_argument("--output", default="metadata.csv")
    parser.add_argument("--sets", nargs="*", default=list(SET_IDS), choices=SET_IDS)
    parser.add_argument(
        "--cache",
        default=str(Path(".instancelab-cache") / "analysis.json"),
        help="analysis cache inside InstanceLab; never the shared repository",
    )
    args = parser.parse_args(argv)

    dataset = load_class_dataset(args.shared_repo, cache=AnalysisCache(args.cache))
    rows = [i for i, source in enumerate(dataset.sources) if source.group in args.sets]
    sources = [dataset.sources[i] for i in rows]
    table = FeatureTable(
        sources=tuple(dataset.table.sources[i] for i in rows),
        feature_names=dataset.table.feature_names,
        values=tuple(dataset.table.values[i] for i in rows),
    )
    names = [source.name for source in sources]
    outcomes = analyze_outcomes(
        names,
        dataset.runs.outcomes,
        upper_bounds=dataset.runs.upper_bounds,
        epsilon=DEFAULT_GOOD_EPSILON,
    )
    export = build_matilda_metadata(names, [s.group for s in sources], table, outcomes)
    Path(args.output).write_text(export.to_csv(), encoding="utf-8")
    print(
        f"Wrote {len(export.rows)} instances, {len(table.feature_names)} features and "
        f"{len(export.algorithms)} algorithms to {args.output}"
    )
    if export.left_out_algorithms:
        print("Left out (unpublished pairs): " + ", ".join(export.left_out_algorithms))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
