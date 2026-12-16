"""Streamlit entry point for the InstanceLab exploratory dashboard."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from instancelab import (
    DEFAULT_GOOD_EPSILON,
    DEFAULT_PCA_FEATURES,
    AnalysisCache,
    analyze_outcomes,
    FEATURE_DEFINITIONS,
    build_academic_summary,
    build_feature_table,
    build_reproducibility_report,
    build_validation_report,
    analyze_algorithm_performance,
    fit_pca_2d,
    parse_instance,
    preprocess_for_pca,
    project_feature_table,
    validate_instance,
)
from instancelab.adapters import (
    INSTANCE_SETS,
    SharedRepositoryError,
    instance_set,
    load_class_dataset,
    find_shared_repository_root,
    shared_repository_fingerprint,
)
from instancelab.analysis import FeatureTable
from instancelab.explain import feature_effects, predict_by_network
from instancelab.recommend import (
    evaluate_by_network,
    fit_recommender,
    recommend,
    recommend_held_out,
)
from instancelab.footprints import (
    DEFAULT_MAX_EDGE,
    DEFAULT_MIN_PURITY,
    build_footprint,
)
from instancelab.matilda import build_matilda_metadata
from instancelab.outcomes import relative_performance_matrix
from instancelab.performance import verified_score_matrix
from instancelab.pilot import fit_pilot
from instancelab.targets import (
    DEFAULT_SPEED_FACTOR,
    TARGETS,
    build_target_matrix,
)
from instancelab.timing import attach_execution_times, read_timing_csv, stale_timings


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_TIMING_CSV = PROJECT_ROOT / "results" / "timing" / "results.csv"
DEFAULT_CACHE_PATH = Path(
    os.environ.get(
        "INSTANCELAB_CACHE",
        PROJECT_ROOT / ".instancelab-cache" / "analysis.json",
    )
)
SET_LABELS = {definition.id: definition.label for definition in INSTANCE_SETS}
SET_COLORS = {
    "synthetic": "#f59e0b",
    "hardened_synthetic": "#b45309",
    "real": "#2563eb",
    "realistic": "#0d9488",
    "hardened": "#dc2626",
    "uploaded": "#7c3aed",
}
SET_SYMBOLS = {
    "synthetic": "circle",
    "hardened_synthetic": "circle-open",
    "real": "diamond",
    "realistic": "square",
    "hardened": "x",
    "uploaded": "star",
}


def bootstrap_shared_repository() -> str | None:
    """Clone the private shared repository when no local checkout exists.

    Hosted environments such as Streamlit Community Cloud have no pre-existing
    checkout of the shared class repository. When ``CLIPP_SHARED_REPO`` is
    unset and the ``SHARED_REPO_URL``/``SHARED_REPO_TOKEN`` secrets are
    configured, a shallow clone is fetched into a cache directory once per
    container lifetime. Large Git LFS-tracked files (road networks,
    geography, ground-truth solutions) are intentionally left as unfetched
    pointer stubs: InstanceLab reads only ``data/input/**/*.txt`` and
    ``data/output``, neither of which is LFS-tracked.
    """

    configured = os.environ.get("CLIPP_SHARED_REPO")
    if configured:
        return configured

    try:
        repo_url = st.secrets.get("SHARED_REPO_URL")
        token = st.secrets.get("SHARED_REPO_TOKEN")
    except Exception:
        return None
    if not repo_url or not token:
        return None

    cache_dir = Path(tempfile.gettempdir()) / "clipp-shared-repo"
    marker = cache_dir / "data" / "input"
    if marker.is_dir():
        return str(cache_dir)
    if cache_dir.exists():
        shutil.rmtree(cache_dir, ignore_errors=True)

    authenticated_url = repo_url.replace("https://", f"https://{token}@", 1)
    env = {**os.environ, "GIT_LFS_SKIP_SMUDGE": "1", "GIT_TERMINAL_PROMPT": "0"}
    try:
        completed = subprocess.run(
            ["git", "clone", "--depth", "1", authenticated_url, str(cache_dir)],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )
    except (subprocess.CalledProcessError, OSError) as error:
        message = getattr(error, "stderr", None) or str(error)
        redacted = message.replace(token, "***")
        st.sidebar.error(f"Could not fetch the shared repository: {redacted}")
        shutil.rmtree(cache_dir, ignore_errors=True)
        return None

    if not marker.is_dir():
        details = (completed.stderr or "no error output").replace(token, "***")
        st.sidebar.error(
            "Cloned the shared repository, but 'data/input' is missing. "
            f"Check SHARED_REPO_URL and the branch. Git said: {details}"
        )
        shutil.rmtree(cache_dir, ignore_errors=True)
        return None
    return str(cache_dir)


def file_fingerprint(paths) -> tuple[tuple[str, int, int], ...]:
    """Cache key for InstanceLab-owned inputs (the timing file)."""

    fingerprint = []
    for path in paths:
        if path.is_file():
            status = path.stat()
            fingerprint.append((str(path), status.st_size, status.st_mtime_ns))
    return tuple(fingerprint)


st.set_page_config(
    page_title="InstanceLab",
    page_icon="🧭",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 2.2rem; padding-bottom: 3rem; }
    [data-testid="stMetric"] {
        border: 1px solid #e2e8f0;
        border-radius: 0.75rem;
        padding: 0.8rem 1rem;
        background: rgba(248, 250, 252, 0.55);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def analyze_repository(
    repository_path: str,
    repository_revision: tuple[tuple[str, int, int], ...],
    timing_path: str,
    local_revision: tuple[tuple[str, int, int], ...],
    selected_sets: tuple[str, ...],
    good_epsilon: float,
) -> dict:
    """Load read-only class data and return compact analysis artifacts.

    Every registered instance set is read (through the on-disk cache), and
    the PCA and comparisons are fitted on the selected sets only. Scores in
    the complete-matrix comparison come only from verified solution files;
    run outcomes also include runs that are reported by class run logs.
    """

    # The revision arguments are part of the cache key only. They change when
    # a recognized instance, published result, run log or timing file changes.
    del repository_revision, local_revision
    dataset = load_class_dataset(
        repository_path,
        cache=AnalysisCache(DEFAULT_CACHE_PATH),
    )
    rows = [
        index
        for index, source in enumerate(dataset.sources)
        if source.group in selected_sets
    ]
    if not rows:
        raise SharedRepositoryError(
            "No valid CLIPP instances are available in the selected instance sets"
        )
    sources = tuple(dataset.sources[index] for index in rows)
    table = FeatureTable(
        sources=tuple(dataset.table.sources[index] for index in rows),
        feature_names=dataset.table.feature_names,
        values=tuple(dataset.table.values[index] for index in rows),
    )
    projection = fit_pca_2d(preprocess_for_pca(table))
    validation_report = build_validation_report(table)
    failures = tuple(
        failure for failure in dataset.failures if failure.source.group in selected_sets
    )
    names = tuple(source.name for source in sources)

    timings = ()
    timing_error = None
    if timing_path and Path(timing_path).is_file():
        try:
            timings = read_timing_csv(timing_path)
        except (OSError, ValueError) as error:
            timing_error = str(error)

    compared, verified_results, unverified = verified_score_matrix(
        names, dataset.runs.outcomes
    )
    results = attach_execution_times(verified_results, timings)
    outdated_timings = stale_timings(verified_results, timings)
    compared_rows = [names.index(name) for name in compared]
    compared_table = FeatureTable(
        sources=tuple(table.sources[index] for index in compared_rows),
        feature_names=table.feature_names,
        values=tuple(table.values[index] for index in compared_rows),
    )
    performance_analysis = None
    performance_error = None
    try:
        performance_analysis = analyze_algorithm_performance(
            compared_table,
            compared,
            results,
        )
    except ValueError as error:
        performance_error = str(error)

    outcome_analysis = analyze_outcomes(
        names,
        dataset.runs.outcomes,
        upper_bounds=dataset.runs.upper_bounds,
        epsilon=good_epsilon,
    )
    selected_names = set(names)
    return {
        "sources": sources,
        "table": table,
        "projection": projection,
        "validation_report": validation_report,
        "failures": failures,
        "performance": performance_analysis,
        "performance_error": performance_error,
        "timings": timings,
        "timing_error": timing_error,
        "unverified_instances": unverified,
        "outdated_timings": outdated_timings,
        "outcomes": outcome_analysis,
        "run_outcomes": tuple(
            outcome
            for outcome in dataset.runs.outcomes
            if outcome.instance in selected_names
        ),
        "conflicts": tuple(
            conflict
            for conflict in dataset.runs.conflicts
            if conflict.instance in selected_names
        ),
        "logs": dataset.runs.logs,
        "row_issues": dataset.runs.row_issues,
        "all_sources": dataset.sources,
        "all_failures": dataset.failures,
        "unrecognized_files": dataset.unrecognized_files,
        "excluded_folders": dataset.excluded_folders,
    }


st.title("InstanceLab")
st.caption(
    "Validated CLIPP instance characteristics and an unsupervised PCA "
    "feature-space projection."
)

st.sidebar.header("Data source")
bootstrapped_repository = bootstrap_shared_repository()
detected_repository = find_shared_repository_root(Path.cwd())
repository_path = st.sidebar.text_input(
    "Shared repository path",
    value=(
        bootstrapped_repository
        or (str(detected_repository) if detected_repository else "")
    ),
    placeholder=r"C:\path\to\street-cleaning-optimization",
)
st.sidebar.caption("The shared repository is read only; InstanceLab writes no data there.")
timing_path = st.sidebar.text_input(
    "Execution-time file",
    value=str(DEFAULT_TIMING_CSV),
    help="Written by `python -m instancelab.timing` for published pairs only.",
)
selected_set_labels = st.sidebar.multiselect(
    "Instance sets",
    options=[definition.label for definition in INSTANCE_SETS],
    default=[definition.label for definition in INSTANCE_SETS],
    help=(
        "The PCA, comparisons and run outcomes use the selected sets. Every "
        "registered set is still validated and listed under Data provenance."
    ),
)
selected_sets = tuple(
    definition.id
    for definition in INSTANCE_SETS
    if definition.label in selected_set_labels
)
good_epsilon = st.sidebar.slider(
    "Near-best tolerance (%)",
    min_value=0.0,
    max_value=5.0,
    value=DEFAULT_GOOD_EPSILON * 100,
    step=0.1,
    help="A valid run is 'good' when its score is within this share of the best score on the instance.",
) / 100
if st.sidebar.button("Reload repository instances", width="stretch"):
    analyze_repository.clear()
    st.rerun()

st.sidebar.divider()
st.sidebar.header("Add one instance")
uploaded_file = st.sidebar.file_uploader(
    "CLIPP text file",
    type=("txt",),
    help="The file is validated in memory and is not written to either repository.",
)

if not repository_path:
    st.info(
        "Enter the local shared-repository path in the sidebar or set "
        "`CLIPP_SHARED_REPO` before starting Streamlit."
    )
    st.stop()

try:
    with st.spinner("Reading, validating and analysing instances…"):
        repository_revision = shared_repository_fingerprint(repository_path)
        local_revision = file_fingerprint(
            (Path(timing_path),) if timing_path else ()
        )
        if not selected_sets:
            st.info("Select at least one instance set in the sidebar.")
            st.stop()
        analysis = analyze_repository(
            repository_path,
            repository_revision,
            timing_path,
            local_revision,
            selected_sets,
            round(good_epsilon, 6),
        )
except (OSError, ValueError) as error:
    st.error(f"Analysis stopped: {error}")
    st.stop()

sources = analysis["sources"]
feature_table = analysis["table"]
pca_result = analysis["projection"]
validation_report = analysis["validation_report"]
repository_failures = analysis["failures"]
performance_analysis = analysis["performance"]
performance_error = analysis["performance_error"]
timing_records = analysis["timings"]
timing_error = analysis["timing_error"]
unbenchmarked_instances = analysis["unverified_instances"]
outdated_timings = analysis["outdated_timings"]
outcome_analysis = analysis["outcomes"]
run_conflicts = analysis["conflicts"]
conflict_counts = {}
for conflict in run_conflicts:
    conflict_counts[conflict.kind] = conflict_counts.get(conflict.kind, 0) + 1

if repository_failures:
    st.warning(
        f"{len(repository_failures)} discovered instance(s) failed validation and "
        "were excluded from the reference PCA."
    )
    with st.expander("Excluded repository instances"):
        for failure in repository_failures:
            st.write(f"**{failure.source.name}:** {failure.reason}")

metadata = pd.DataFrame(
    {
        "name": [source.name for source in sources],
        "group": [source.group for source in sources],
        "network": [source.network for source in sources],
        "path": [str(source.path) for source in sources],
    }
)
features = pd.DataFrame(feature_table.values, columns=feature_table.feature_names)
coordinates = pd.DataFrame(pca_result.coordinates, columns=("pc1", "pc2"))
instance_data = pd.concat((metadata, features, coordinates), axis=1)
reproducibility_report = build_reproducibility_report(
    metadata["name"].tolist(),
    metadata["group"].tolist(),
    feature_table,
    pca_result,
    validation_report,
    tuple(
        (failure.source.name, failure.source.group, failure.reason)
        for failure in repository_failures
    ),
    performance=performance_analysis,
    outcomes=outcome_analysis,
    conflict_counts=conflict_counts,
)
academic_summary = build_academic_summary(
    metadata["name"].tolist(),
    metadata["group"].tolist(),
    feature_table,
    pca_result,
    validation_report,
    tuple(
        (failure.source.name, failure.source.group, failure.reason)
        for failure in repository_failures
    ),
    performance=performance_analysis,
    outcomes=outcome_analysis,
    conflict_counts=conflict_counts,
)

uploaded_table = None
uploaded_name = None
if uploaded_file is not None:
    try:
        uploaded_text = uploaded_file.getvalue().decode("utf-8-sig")
        uploaded_instance = parse_instance(uploaded_text, source=uploaded_file.name)
        upload_issues = validate_instance(uploaded_instance)
        if upload_issues:
            st.sidebar.error(f"Invalid instance: {len(upload_issues)} issue(s)")
            with st.sidebar.expander("Validation details"):
                for issue in upload_issues:
                    st.write(f"**{issue.code}:** {issue.message}")
        else:
            uploaded_table = build_feature_table((uploaded_instance,))
            uploaded_name = Path(uploaded_file.name).stem
            uploaded_coordinate = project_feature_table(uploaded_table, pca_result)[0]
            display_name = Path(uploaded_file.name).stem
            if display_name in set(instance_data["name"]):
                display_name = f"{display_name} (uploaded)"
            uploaded_values = uploaded_table.as_rows()[0]
            uploaded_values.pop("source")
            uploaded_row = {
                "name": display_name,
                "group": "uploaded",
                "network": display_name,
                "path": "In-memory upload",
                **uploaded_values,
                "pc1": uploaded_coordinate[0],
                "pc2": uploaded_coordinate[1],
            }
            instance_data = pd.concat(
                (instance_data, pd.DataFrame((uploaded_row,))),
                ignore_index=True,
            )
            st.sidebar.success(
                "Valid instance projected with the existing reference PCA."
            )
            st.sidebar.caption(
                f"PC1 = {uploaded_coordinate[0]:.3f}, "
                f"PC2 = {uploaded_coordinate[1]:.3f}. "
                "The PCA axes were not re-fitted."
            )
    except (UnicodeDecodeError, OSError, ValueError) as error:
        st.sidebar.error(f"Upload could not be analysed: {error}")

pilot_result = None
pilot_error = None
try:
    performance_algorithms, performance_rows, _ = relative_performance_matrix(
        outcome_analysis
    )
    if performance_algorithms:
        pilot_result = fit_pilot(
            pca_result.preprocessing,
            performance_rows,
            performance_algorithms,
            pca_coordinates=pca_result.coordinates,
        )
except ValueError as error:
    pilot_error = str(error)

metric_1, metric_2, metric_3, metric_4 = st.columns(4)
metric_1.metric("Reference set", len(sources))
metric_2.metric("Displayed points", len(instance_data))
metric_3.metric("Catalog features", len(feature_table.feature_names))
metric_4.metric(
    "2D variance retained",
    f"{pca_result.total_explained_variance_ratio:.1%}",
)

(
    space_tab,
    compare_tab,
    details_tab,
    interpretation_tab,
    validation_tab,
    performance_tab,
    outcomes_tab,
    footprints_tab,
    explanations_tab,
    recommendation_tab,
    provenance_tab,
) = st.tabs(
    (
        "Instance space",
        "Compare instances",
        "Instance details",
        "Interpretation",
        "Scientific validation",
        "Algorithm performance",
        "Run outcomes",
        "Footprints",
        "Explanations",
        "Recommendation",
        "Data provenance",
    )
)

with space_tab:
    st.subheader("2D PCA instance space")
    st.caption(
        "Each point is one validated instance. Distance means similarity under "
        "the selected and standardized characteristics—not algorithm performance. "
        "Paths connect the variants of one road network in the order they were "
        "derived (real → realistic → hardened; synthetic → hardened synthetic)."
    )
    control_1, control_2, control_3, control_4 = st.columns((3, 2, 1, 1))
    with control_1:
        visible_groups = st.multiselect(
            "Visible instance sets",
            options=instance_data["group"].drop_duplicates().tolist(),
            default=instance_data["group"].drop_duplicates().tolist(),
            format_func=lambda group: SET_LABELS.get(group, group.title()),
        )
    with control_2:
        colour_mode = st.selectbox(
            "Colour points by",
            ("Instance set", "Near-best share", "Valid runs"),
            help=(
                "Near-best share: fraction of the attempted algorithms whose valid "
                "score is within the near-best tolerance of the best score. Low "
                "values mean the instance separates the algorithms."
            ),
        )
    with control_3:
        show_paths = st.checkbox("Network paths", value=True)
    with control_4:
        show_labels = st.checkbox("Point labels", value=False)

    outcome_by_instance = pd.DataFrame(outcome_analysis.instance_rows())
    plot_data = instance_data.loc[instance_data["group"].isin(visible_groups)].merge(
        outcome_by_instance[["instance", "near_best_share", "valid", "attempted"]],
        left_on="name",
        right_on="instance",
        how="left",
    )
    plot_data["set"] = plot_data["group"].map(
        lambda group: SET_LABELS.get(group, group.title())
    )
    hover_data = {
        "set": True,
        "network": True,
        "num_junctions": ":,.0f",
        "num_streets": ":,.0f",
        "num_vehicles": ":,.0f",
        "mandatory_service_fraction": ":.3f",
        "mandatory_time_pressure": ":.3f",
        "near_best_share": ":.2f",
        "valid": True,
        "pc1": ":.3f",
        "pc2": ":.3f",
    }
    if colour_mode == "Instance set":
        figure = px.scatter(
            plot_data,
            x="pc1",
            y="pc2",
            color="group",
            symbol="group",
            text="name" if show_labels else None,
            hover_name="name",
            hover_data=hover_data,
            color_discrete_map=SET_COLORS,
            symbol_map=SET_SYMBOLS,
            labels={"group": "Instance set"},
        )
        figure.for_each_trace(
            lambda trace: trace.update(name=SET_LABELS.get(trace.name, trace.name))
        )
    else:
        colour_column = "near_best_share" if colour_mode == "Near-best share" else "valid"
        figure = px.scatter(
            plot_data,
            x="pc1",
            y="pc2",
            color=colour_column,
            symbol="group",
            text="name" if show_labels else None,
            hover_name="name",
            hover_data=hover_data,
            symbol_map=SET_SYMBOLS,
            color_continuous_scale="Viridis",
            labels={
                "group": "Instance set",
                "near_best_share": "Near-best share",
                "valid": "Valid runs",
            },
        )
        figure.for_each_trace(
            lambda trace: trace.update(name=SET_LABELS.get(trace.name, trace.name))
        )
    figure.update_traces(
        marker={"size": 13, "line": {"width": 1, "color": "white"}},
        textposition="top center",
    )
    if show_paths:
        stage = {
            definition.id: (definition.family, definition.stage)
            for definition in INSTANCE_SETS
        }
        for network, members in plot_data.groupby("network"):
            members = members.assign(
                _order=members["group"].map(lambda group: stage.get(group, ("", 99)))
            ).sort_values("_order")
            for family, family_members in members.groupby(
                members["_order"].map(lambda order: order[0])
            ):
                if len(family_members) < 2:
                    continue
                figure.add_scatter(
                    x=family_members["pc1"],
                    y=family_members["pc2"],
                    mode="lines",
                    line={"width": 1, "color": "#94a3b8"},
                    hoverinfo="skip",
                    showlegend=False,
                )
        # Keep the paths underneath the markers.
        figure.data = tuple(
            trace for trace in figure.data if trace.mode == "lines"
        ) + tuple(trace for trace in figure.data if trace.mode != "lines")
    figure.update_layout(
        height=620,
        legend_title_text="Instance set",
        xaxis_title=(
            f"PC1 ({pca_result.explained_variance_ratio[0]:.1%} variance)"
        ),
        yaxis_title=(
            f"PC2 ({pca_result.explained_variance_ratio[1]:.1%} variance)"
        ),
    )
    figure.add_hline(y=0, line_width=1, line_dash="dot", line_color="#94a3b8")
    figure.add_vline(x=0, line_width=1, line_dash="dot", line_color="#94a3b8")
    st.plotly_chart(figure, width="stretch")

with compare_tab:
    st.subheader("Instance comparison")
    default_names = instance_data["name"].head(5).tolist()
    selected_names = st.multiselect(
        "Instances",
        options=instance_data["name"].tolist(),
        default=default_names,
    )
    display_columns = [
        "name",
        "group",
        "num_junctions",
        "num_streets",
        "num_vehicles",
        "mandatory_service_fraction",
        "bidirectional_street_fraction",
        "mandatory_length_per_vehicle",
        "mean_mandatory_fleet_coverage",
        "mandatory_time_pressure",
        "max_mandatory_round_trip_ratio",
        "pc1",
        "pc2",
    ]
    comparison = instance_data.loc[
        instance_data["name"].isin(selected_names), display_columns
    ]
    st.dataframe(comparison, hide_index=True, width="stretch")
    st.download_button(
        "Download full feature table (CSV)",
        data=instance_data.drop(columns=["path"]).to_csv(index=False),
        file_name="instancelab_features.csv",
        mime="text/csv",
    )

with details_tab:
    st.subheader("Inspect one instance")
    selected_instance = st.selectbox("Instance", instance_data["name"].tolist())
    selected_row = instance_data.loc[
        instance_data["name"] == selected_instance
    ].iloc[0]
    detail_1, detail_2, detail_3, detail_4 = st.columns(4)
    detail_1.metric("Junctions", f"{selected_row['num_junctions']:,.0f}")
    detail_2.metric("Streets", f"{selected_row['num_streets']:,.0f}")
    detail_3.metric("Vehicles", f"{selected_row['num_vehicles']:,.0f}")
    detail_4.metric(
        "Mandatory service",
        f"{selected_row['mandatory_service_fraction']:.1%}",
    )
    st.caption(
        f"PCA position: PC1 = {selected_row['pc1']:.3f}, "
        f"PC2 = {selected_row['pc2']:.3f}"
    )
    feature_details = pd.DataFrame(
        {
            "group": [definition.group for definition in FEATURE_DEFINITIONS],
            "feature": [definition.name for definition in FEATURE_DEFINITIONS],
            "value": [selected_row[definition.name] for definition in FEATURE_DEFINITIONS],
            "meaning": [definition.description for definition in FEATURE_DEFINITIONS],
        }
    )
    st.dataframe(feature_details, hide_index=True, width="stretch")

with interpretation_tab:
    st.subheader("What shapes PC1 and PC2?")
    st.caption(
        "Loadings show contribution and direction. Positive does not mean good, "
        "and negative does not mean bad."
    )
    loading_table = pd.DataFrame(pca_result.loading_rows())
    long_loadings = loading_table.melt(
        id_vars="feature",
        value_vars=("pc1_loading", "pc2_loading"),
        var_name="component",
        value_name="loading",
    )
    loading_figure = px.bar(
        long_loadings,
        x="loading",
        y="feature",
        color="component",
        barmode="group",
        orientation="h",
        color_discrete_map={
            "pc1_loading": "#2563eb",
            "pc2_loading": "#f59e0b",
        },
    )
    loading_figure.update_layout(height=560, yaxis_title=None, legend_title_text="Axis")
    st.plotly_chart(loading_figure, width="stretch")

    st.subheader("Selected PCA inputs")
    st.dataframe(
        pd.DataFrame(
            {
                "feature": [feature.name for feature in DEFAULT_PCA_FEATURES],
                "transformation": [
                    feature.transformation for feature in DEFAULT_PCA_FEATURES
                ],
                "reason": [feature.rationale for feature in DEFAULT_PCA_FEATURES],
            }
        ),
        hide_index=True,
        width="stretch",
    )
    st.warning(
        f"This is exploratory unsupervised PCA on a small {len(sources)}-instance "
        "reference set. It is not an algorithm footprint or performance predictor."
    )
    with st.expander("Research basis and current scope"):
        st.markdown(
            """
            Full Instance Space Analysis relates measurable instance features to
            algorithm performance and can construct regions of good performance
            called *algorithm footprints*. InstanceLab implements validated
            characteristics, comparison, an unsupervised 2D PCA projection,
            sensitivity diagnostics and a separate descriptive overlay of the
            currently committed algorithm scores.

            This deliberate boundary follows the professor's references:
            [Gurobi stress-testing webinar](https://www.gurobi.com/resources/webinar-events/stress-testing-algorithms-kate-smith-miles-replay/),
            [InstanceSpace toolkit](https://github.com/andremun/InstanceSpace),
            [MATILDA](https://matilda.unimelb.edu.au/) and
            [OPTIMA](https://optima.org.au/instance/).
            Algorithm footprints and performance prediction remain deferred until
            published results cover more diverse instances and more algorithms.
            """
        )

with validation_tab:
    st.subheader("Scientific validation diagnostics")
    st.caption(
        "These checks measure redundancy, instance extremeness and sensitivity "
        "of the exploratory 2D PCA. They are evidence for interpretation, not a "
        "claim that a small reference set is conclusive."
    )

    validation_1, validation_2, validation_3, validation_4 = st.columns(4)
    validation_1.metric(
        "Maximum |correlation|",
        f"{validation_report.maximum_absolute_correlation:.3f}",
    )
    validation_2.metric(
        f"Pairs above {validation_report.correlation_threshold:.2f}",
        len(validation_report.high_correlations),
    )
    validation_3.metric(
        "Mean LOO similarity",
        f"{validation_report.mean_subspace_similarity:.3f}",
    )
    validation_4.metric(
        "Minimum LOO similarity",
        f"{validation_report.minimum_subspace_similarity:.3f}",
    )

    st.subheader("Selected-feature correlation")
    st.caption(
        "Pearson correlation is computed after the documented transformations. "
        "Large absolute values identify possible double-weighting, not causation."
    )
    correlation_frame = pd.DataFrame(
        validation_report.correlation_matrix,
        index=validation_report.feature_names,
        columns=validation_report.feature_names,
    )
    correlation_figure = px.imshow(
        correlation_frame,
        zmin=-1,
        zmax=1,
        color_continuous_scale="RdBu_r",
        text_auto=".2f",
        aspect="auto",
        labels={"color": "Pearson r"},
    )
    correlation_figure.update_layout(height=650)
    st.plotly_chart(correlation_figure, width="stretch")

    correlation_pairs_frame = pd.DataFrame(
        {
            "feature_1": [
                pair.left for pair in validation_report.high_correlations
            ],
            "feature_2": [
                pair.right for pair in validation_report.high_correlations
            ],
            "pearson_r": [
                pair.correlation for pair in validation_report.high_correlations
            ],
        }
    )
    if validation_report.high_correlations:
        st.dataframe(
            correlation_pairs_frame,
            hide_index=True,
            width="stretch",
        )
    else:
        st.info(
            "No selected PCA feature pair reaches the configured absolute "
            f"correlation threshold of {validation_report.correlation_threshold:.2f}."
        )

    source_names = {
        source_value: source.name
        for source_value, source in zip(feature_table.sources, sources, strict=True)
    }
    extremeness_frame = pd.DataFrame(
        {
            "instance": [
                source_names[row.source] for row in validation_report.extremeness
            ],
            "rms_z_score": [
                row.rms_z_score for row in validation_report.extremeness
            ],
            "largest_abs_z": [
                row.max_abs_z_score for row in validation_report.extremeness
            ],
            "driving_feature": [
                row.dominant_feature for row in validation_report.extremeness
            ],
            "signed_z": [
                row.dominant_z_score for row in validation_report.extremeness
            ],
        }
    )
    stability_frame = pd.DataFrame(
        {
            "omitted_instance": [
                source_names[fold.omitted_source]
                for fold in validation_report.stability_folds
            ],
            "subspace_similarity": [
                fold.subspace_similarity
                for fold in validation_report.stability_folds
            ],
            "variance_retained": [
                fold.variance_retained for fold in validation_report.stability_folds
            ],
        }
    ).sort_values("subspace_similarity")
    left_column, right_column = st.columns(2)
    with left_column:
        st.subheader("Most extreme reference rows")
        st.caption(
            f"RMS z-score summarizes distance across the {len(DEFAULT_PCA_FEATURES)} standardized inputs. "
            "A high value is a review signal, not proof of an invalid outlier."
        )
        st.dataframe(
            extremeness_frame.round(4),
            hide_index=True,
            width="stretch",
        )

    with right_column:
        st.subheader("Leave-one-out PCA sensitivity")
        st.caption(
            "Each row re-fits PCA after omitting that instance. Subspace similarity "
            "is sign- and rotation-invariant; 1.0 means unchanged 2D axes."
        )
        st.dataframe(
            stability_frame.round(4),
            hide_index=True,
            width="stretch",
        )

    retained_low, retained_high = validation_report.variance_retained_range
    st.info(
        "Across leave-one-out fits, the 2D explained variance ranges from "
        f"{retained_low:.1%} to {retained_high:.1%}. Interpret all diagnostics "
        "together with the small reference-set limitation."
    )

    st.subheader("Reproducible exports")
    st.caption(
        "Exports contain reference-instance names and scientific results, but no "
        "local filesystem paths. Uploaded points are intentionally excluded from "
        "the fitted reference report."
    )
    export_1, export_2, export_3, export_4, export_5 = st.columns(5)
    with export_1:
        st.download_button(
            "Full report (JSON)",
            data=json.dumps(
                reproducibility_report,
                indent=2,
                sort_keys=True,
            ),
            file_name="instancelab_analysis_report.json",
            mime="application/json",
            width="stretch",
        )
    with export_2:
        st.download_button(
            "PCA coordinates (CSV)",
            data=instance_data.iloc[: len(sources)][
                ["name", "group", "pc1", "pc2"]
            ].to_csv(index=False),
            file_name="instancelab_pca_coordinates.csv",
            mime="text/csv",
            width="stretch",
        )
    with export_3:
        st.download_button(
            "Extremeness (CSV)",
            data=extremeness_frame.to_csv(index=False),
            file_name="instancelab_extremeness.csv",
            mime="text/csv",
            width="stretch",
        )
    with export_4:
        st.download_button(
            "LOO stability (CSV)",
            data=stability_frame.to_csv(index=False),
            file_name="instancelab_loo_stability.csv",
            mime="text/csv",
            width="stretch",
        )
    with export_5:
        st.download_button(
            "Academic summary (MD)",
            data=academic_summary,
            file_name="instancelab_academic_summary.md",
            mime="text/markdown",
            width="stretch",
        )

with performance_tab:
    st.subheader("Verified score analysis")
    st.caption(
        "Stored solutions are parsed, validated and re-scored in memory. The "
        "comparison uses the largest complete matrix of verified scores: "
        "instances with at least one valid published solution, and the "
        "algorithms that have a valid published solution on all of them. "
        "Runs known only from class run logs are in the Run outcomes tab. "
        "This section is descriptive; it does not infer algorithm footprints."
    )

    if unbenchmarked_instances:
        st.info(
            f"{len(unbenchmarked_instances)} instance(s) have no valid published "
            "solution file and are left out of this comparison: "
            + ", ".join(unbenchmarked_instances)
        )

    if performance_analysis is None:
        st.info(
            "A complete result matrix for at least two algorithms is required. "
            f"Current status: {performance_error or 'no comparable results found'}."
        )
    else:
        score_frame = pd.DataFrame(performance_analysis.score_rows())
        algorithms = list(performance_analysis.algorithms)
        score_values = score_frame[algorithms]
        score_frame["winner"] = score_values.apply(
            lambda row: ", ".join(
                algorithm
                for algorithm in algorithms
                if abs(row[algorithm] - row.max()) <= 1e-12
            ),
            axis=1,
        )

        summary_frame = pd.DataFrame(
            {
                "algorithm": [
                    summary.algorithm for summary in performance_analysis.summaries
                ],
                "mean_score": [
                    summary.mean_score for summary in performance_analysis.summaries
                ],
                "minimum_score": [
                    summary.minimum_score
                    for summary in performance_analysis.summaries
                ],
                "maximum_score": [
                    summary.maximum_score
                    for summary in performance_analysis.summaries
                ],
                "best_count": [
                    summary.best_count for summary in performance_analysis.summaries
                ],
            }
        )
        best_summary = max(
            performance_analysis.summaries,
            key=lambda summary: summary.mean_score,
        )
        performance_1, performance_2, performance_3, performance_4 = st.columns(4)
        performance_1.metric("Algorithms", len(algorithms))
        performance_2.metric("Complete instances", len(score_frame))
        performance_3.metric("Highest mean score", best_summary.algorithm)
        timed_pairs = sum(summary.timed_count for summary in performance_analysis.summaries)
        performance_4.metric(
            "Timed published pairs",
            f"{timed_pairs}/{len(algorithms) * len(score_frame)}",
        )
        st.dataframe(summary_frame.round(4), hide_index=True, width="stretch")

        if best_summary.best_count == len(score_frame):
            st.warning(
                f"{best_summary.algorithm} has the best stored score on all "
                f"{len(score_frame)} reference instances. This supports descriptive "
                "comparison, but there is no contrasting winner region from which "
                "to infer algorithm footprints."
            )

        st.subheader("Performance over the PCA feature space")
        selected_algorithm = st.selectbox(
            "Score shown by colour",
            algorithms,
            key="performance_algorithm",
        )
        performance_plot = (
            instance_data.iloc[: len(sources)][["name", "group", "pc1", "pc2"]]
            .merge(score_frame, left_on="name", right_on="instance", how="inner")
        )
        score_figure = px.scatter(
            performance_plot,
            x="pc1",
            y="pc2",
            color=selected_algorithm,
            symbol="group",
            hover_name="name",
            hover_data={
                "group": True,
                selected_algorithm: ":.4f",
                "pc1": ":.3f",
                "pc2": ":.3f",
            },
            color_continuous_scale="Viridis",
            labels={selected_algorithm: "Official score"},
        )
        score_figure.update_traces(
            marker={"size": 14, "line": {"width": 1, "color": "white"}}
        )
        score_figure.update_layout(
            height=600,
            legend={
                "orientation": "h",
                "yanchor": "bottom",
                "y": 1.02,
                "xanchor": "left",
                "x": 0.0,
                "title_text": "Instance group",
            },
            coloraxis_colorbar={
                "title": "Official score",
                "x": 1.02,
                "len": 0.75,
            },
            margin={"r": 120},
        )
        score_figure.add_hline(
            y=0,
            line_width=1,
            line_dash="dot",
            line_color="#94a3b8",
        )
        score_figure.add_vline(
            x=0,
            line_width=1,
            line_dash="dot",
            line_color="#94a3b8",
        )
        st.plotly_chart(score_figure, width="stretch")

        if len(algorithms) == 2:
            gap_name = f"{algorithms[0]}_minus_{algorithms[1]}"
            score_frame[gap_name] = (
                score_frame[algorithms[0]] - score_frame[algorithms[1]]
            )
        st.subheader("Scores by instance")
        st.dataframe(score_frame.round(4), hide_index=True, width="stretch")

        correlation_frame = pd.DataFrame(
            {
                "feature": [
                    row.feature for row in performance_analysis.correlations
                    if row.pearson_r is not None
                ],
                "algorithm": [
                    row.algorithm for row in performance_analysis.correlations
                    if row.pearson_r is not None
                ],
                "pearson_r": [
                    row.pearson_r for row in performance_analysis.correlations
                    if row.pearson_r is not None
                ],
            }
        )
        if not correlation_frame.empty:
            correlation_frame["absolute_r"] = correlation_frame["pearson_r"].abs()
            correlation_frame = correlation_frame.sort_values(
                "absolute_r",
                ascending=False,
            )
            st.subheader("Feature-score relationships")
            st.caption(
                "Pearson correlations are descriptive associations over only "
                f"{len(score_frame)} instances. The synthetic/real group split may drive part of an "
                "association; these values do not establish causation or predictive "
                "accuracy."
            )
            correlation_figure = px.bar(
                correlation_frame,
                x="pearson_r",
                y="feature",
                color="algorithm",
                barmode="group",
                orientation="h",
            )
            correlation_figure.update_layout(height=620, yaxis_title=None)
            st.plotly_chart(correlation_figure, width="stretch")
            st.dataframe(
                correlation_frame.drop(columns="absolute_r").round(4),
                hide_index=True,
                width="stretch",
            )

        st.download_button(
            "Download algorithm scores (CSV)",
            data=score_frame.to_csv(index=False),
            file_name="instancelab_algorithm_scores.csv",
            mime="text/csv",
        )

        st.subheader("Execution time")
        st.caption(
            "Published solutions carry no timings. `python -m instancelab.timing` "
            "re-runs only the published (instance, algorithm) pairs and times the "
            "algorithm call. A time is shown only when the re-run reproduced the "
            "published score, so each time belongs to the scored solution. "
            "Algorithms without published results are never executed."
        )
        if timing_error:
            st.error(f"Execution-time file could not be read: {timing_error}")
        if not performance_analysis.execution_times_available:
            st.info(
                "No execution times are available yet. Run "
                "`python -m instancelab.timing --shared-repo <path>` to measure "
                "the published pairs."
            )
        else:
            time_frame = pd.DataFrame(performance_analysis.time_rows())
            time_summary = pd.DataFrame(
                {
                    "algorithm": [s.algorithm for s in performance_analysis.summaries],
                    "timed_instances": [
                        s.timed_count for s in performance_analysis.summaries
                    ],
                    "median_seconds": [
                        s.median_seconds for s in performance_analysis.summaries
                    ],
                    "mean_seconds": [
                        s.mean_seconds for s in performance_analysis.summaries
                    ],
                    "maximum_seconds": [
                        s.maximum_seconds for s in performance_analysis.summaries
                    ],
                }
            )
            st.dataframe(time_summary.round(4), hide_index=True, width="stretch")
            long_times = time_frame.melt(
                id_vars="instance",
                var_name="algorithm",
                value_name="seconds",
            ).dropna()
            long_times = long_times.merge(
                instance_data[["name", "group", "num_streets"]],
                left_on="instance",
                right_on="name",
                how="left",
            )
            time_figure = px.scatter(
                long_times,
                x="num_streets",
                y="seconds",
                color="algorithm",
                symbol="group",
                hover_name="instance",
                log_x=True,
                log_y=True,
                labels={"num_streets": "Streets (M)", "seconds": "Seconds"},
            )
            time_figure.update_traces(marker={"size": 12})
            time_figure.update_layout(height=520)
            st.plotly_chart(time_figure, width="stretch")
            st.dataframe(time_frame.round(4), hide_index=True, width="stretch")

            time_correlations = pd.DataFrame(
                {
                    "feature": [r.feature for r in performance_analysis.time_correlations],
                    "algorithm": [
                        r.algorithm for r in performance_analysis.time_correlations
                    ],
                    "pearson_r_log10_seconds": [
                        r.pearson_r for r in performance_analysis.time_correlations
                    ],
                    "timed_instances": [
                        r.timed_instances for r in performance_analysis.time_correlations
                    ],
                }
            ).dropna(subset=["pearson_r_log10_seconds"])
            if not time_correlations.empty:
                st.subheader("Feature-time relationships")
                st.caption(
                    "Pearson r between each standardized PCA input and log10(seconds). "
                    "Descriptive only; one run per pair on one machine."
                )
                st.dataframe(
                    time_correlations.sort_values(
                        "pearson_r_log10_seconds", key=abs, ascending=False
                    ).round(4),
                    hide_index=True,
                    width="stretch",
                )
            st.download_button(
                "Download execution times (CSV)",
                data=time_frame.to_csv(index=False),
                file_name="instancelab_execution_times.csv",
                mime="text/csv",
            )

        outdated_keys = {(r.instance, r.algorithm) for r in outdated_timings}
        unreproduced = [
            record for record in timing_records
            if record.status != "ok" or not record.score_matches
            or (record.instance, record.algorithm) in outdated_keys
        ]
        if unreproduced:
            with st.expander(
                f"{len(unreproduced)} timed pair(s) without a reportable time"
            ):
                st.caption(
                    "A differing re-run score means the published solution was "
                    "produced by an earlier version of the algorithm code. A pair "
                    "whose published solution changed after timing is listed until "
                    "`python -m instancelab.timing --resume` measures it again."
                )
                st.dataframe(
                    pd.DataFrame(
                        {
                            "instance": [r.instance for r in unreproduced],
                            "algorithm": [r.algorithm for r in unreproduced],
                            "status": [r.status for r in unreproduced],
                            "published_score": [r.published_score for r in unreproduced],
                            "re_run_score": [r.run_score for r in unreproduced],
                            "re_run_seconds": [r.seconds for r in unreproduced],
                            "reason": [
                                "published solution changed after timing"
                                if (r.instance, r.algorithm) in outdated_keys
                                else r.reason
                                for r in unreproduced
                            ],
                        }
                    ).round(4),
                    hide_index=True,
                    width="stretch",
                )

with outcomes_tab:
    st.subheader("Run outcomes of every algorithm")
    st.caption(
        "One cell per (instance, algorithm). Valid runs are coloured by their "
        "score relative to the best published score on the same instance, "
        "which keeps instance sets with different score ceilings comparable. "
        "Timeouts, failures and invalid solutions are outcomes, not gaps; "
        "MISSING means no run was published. Verified runs were re-scored from "
        "solution files by InstanceLab; reported runs come from class run logs."
    )
    if not outcome_analysis.algorithms:
        st.info("No run outcomes were found for the selected instance sets.")
    else:
        cell_frame = pd.DataFrame(outcome_analysis.cell_rows())
        algorithm_frame = pd.DataFrame(outcome_analysis.algorithm_rows())
        instance_frame = pd.DataFrame(outcome_analysis.instance_rows())

        status_counts = cell_frame["status"].value_counts()
        outcome_1, outcome_2, outcome_3, outcome_4 = st.columns(4)
        outcome_1.metric("Algorithms", len(outcome_analysis.algorithms))
        outcome_2.metric("Instances", len(outcome_analysis.instances))
        outcome_3.metric(
            "Valid runs",
            f"{int(status_counts.get('VALID', 0))}/{len(cell_frame)}",
        )
        valid_cells = cell_frame.loc[cell_frame["status"] == "VALID"]
        outcome_4.metric(
            "Verified share of valid runs",
            "–"
            if valid_cells.empty
            else f"{(valid_cells['evidence'] == 'verified').mean():.0%}",
        )

        relative = cell_frame.pivot(
            index="instance", columns="algorithm", values="rel_best"
        ).reindex(index=list(outcome_analysis.instances), columns=list(outcome_analysis.algorithms))
        labels = cell_frame.assign(
            label=cell_frame.apply(
                lambda row: f"{row['rel_best']:.3f}"
                if row["status"] == "VALID"
                else row["status"][:4],
                axis=1,
            )
        ).pivot(index="instance", columns="algorithm", values="label").reindex(
            index=list(outcome_analysis.instances),
            columns=list(outcome_analysis.algorithms),
        )
        heatmap = px.imshow(
            relative,
            color_continuous_scale="Viridis",
            zmin=max(0.0, float(relative.min().min()) if relative.notna().any().any() else 0.0),
            zmax=1.0,
            aspect="auto",
            labels={"color": "Score / best"},
        )
        heatmap.update_traces(text=labels.values, texttemplate="%{text}", textfont_size=10)
        heatmap.update_layout(
            height=max(420, 22 * len(outcome_analysis.instances) + 160),
            xaxis={"side": "top", "tickangle": -35, "title": None},
            yaxis_title=None,
        )
        st.plotly_chart(heatmap, width="stretch")
        st.caption(
            "Blank cells with TIME, FAIL, INVA or MISS are timeouts, failures, "
            "invalid published solutions and unpublished pairs."
        )

        st.subheader("Algorithms")
        st.dataframe(algorithm_frame.round(4), hide_index=True, width="stretch")

        st.subheader("Instances")
        st.caption(
            f"Near-best count: valid runs within {outcome_analysis.epsilon:.1%} of the "
            "best score. Best / bound: the best published score divided by a "
            "provable upper bound where a class log published one; 1.0 means the "
            "best published solution is optimal."
        )
        st.dataframe(instance_frame.round(4), hide_index=True, width="stretch")

        provenance_frame = pd.DataFrame(
            [
                {
                    "instance": outcome.instance,
                    "algorithm": outcome.algorithm,
                    "status": outcome.status,
                    "evidence": outcome.evidence,
                    "score": outcome.score,
                    "coverage": outcome.coverage,
                    "efficiency": outcome.efficiency,
                    "seconds": outcome.seconds,
                    "time_limit_seconds": outcome.time_limit_seconds,
                    "source": outcome.source,
                    "seconds_source": outcome.seconds_source,
                    "note": outcome.note,
                }
                for outcome in analysis["run_outcomes"]
            ]
        )
        download_1, download_2, download_3 = st.columns(3)
        with download_1:
            st.download_button(
                "Run outcomes with provenance (CSV)",
                data=provenance_frame.to_csv(index=False),
                file_name="instancelab_run_outcomes.csv",
                mime="text/csv",
                width="stretch",
            )
        with download_2:
            st.download_button(
                "Relative performance matrix (CSV)",
                data=cell_frame.to_csv(index=False),
                file_name="instancelab_outcome_matrix.csv",
                mime="text/csv",
                width="stretch",
            )
        with download_3:
            st.download_button(
                "Instance summary (CSV)",
                data=instance_frame.to_csv(index=False),
                file_name="instancelab_instance_outcomes.csv",
                mime="text/csv",
                width="stretch",
            )

with footprints_tab:
    st.subheader("Algorithm footprints")
    st.caption(
        "A footprint is the region of the 2D instance space where an algorithm "
        "is good. It is built from the triangulation of the instances where the "
        "algorithm is good, without triangles that join distant instances or "
        "that contain too many instances where it is not good. Area is a share "
        "of the whole space; density 1 means as dense as the space on average; "
        "purity is the share of good instances inside the footprint. The space "
        "is the unsupervised PCA above, and with a few dozen instances these "
        "regions describe the published runs; they are not predictions."
    )
    if not outcome_analysis.algorithms:
        st.info("No run outcomes are available for the selected instance sets.")
    else:
        target_labels = {target.label: target for target in TARGETS}
        footprint_1, footprint_2 = st.columns((2, 3))
        with footprint_1:
            chosen_target = target_labels[
                st.selectbox(
                    "What counts as good",
                    list(target_labels),
                    help="\n\n".join(
                        f"**{target.label}:** {target.question}" for target in TARGETS
                    ),
                )
            ]
        with footprint_2:
            st.caption(chosen_target.question)
        with st.expander("Footprint parameters"):
            parameter_1, parameter_2, parameter_3 = st.columns(3)
            max_edge = parameter_1.slider(
                "Longest triangle edge (share of the space diameter)",
                0.05, 1.0, DEFAULT_MAX_EDGE, 0.05,
            )
            min_purity = parameter_2.slider(
                "Minimum triangle purity", 0.0, 1.0, DEFAULT_MIN_PURITY, 0.05
            )
            speed_factor = parameter_3.slider(
                "Speed factor (near-best and fast)",
                1.0, 10.0, DEFAULT_SPEED_FACTOR, 0.5,
                help="A near-best run is fast when it takes at most this factor "
                "times the fastest near-best run on the instance (or one second more).",
            )

        target_matrix = build_target_matrix(
            outcome_analysis, chosen_target.id, speed_factor=speed_factor
        )
        space_options = ["PCA (features only)"]
        if pilot_result is not None:
            space_options.append("PILOT (fitted to performance)")
        chosen_space = st.radio(
            "Instance space",
            space_options,
            horizontal=True,
            help="PCA keeps the directions of largest feature variance. PILOT "
            "chooses axes that also reconstruct algorithm performance, so "
            "regions of good and poor performance tend to separate better. "
            "See the Explanations tab.",
        )
        use_pilot = chosen_space.startswith("PILOT")
        coordinates = [
            tuple(point)
            for point in (pilot_result.coordinates if use_pilot else pca_result.coordinates)
        ]
        footprints = {
            algorithm: build_footprint(
                coordinates,
                target_matrix.column(algorithm),
                algorithm=algorithm,
                target=chosen_target.id,
                max_edge=max_edge,
                min_purity=min_purity,
            )
            for algorithm in target_matrix.algorithms
        }
        counts = {count.algorithm: count for count in target_matrix.counts()}
        summary = pd.DataFrame(
            [
                {
                    "algorithm": algorithm,
                    "good": counts[algorithm].good,
                    "not good": counts[algorithm].not_good,
                    "unknown": counts[algorithm].unknown,
                    "area": footprint.area,
                    "density": footprint.density,
                    "purity": footprint.purity,
                    "coverage": footprint.coverage,
                }
                for algorithm, footprint in footprints.items()
            ]
        )
        st.dataframe(summary.round(3), hide_index=True, width="stretch")

        shown_algorithm = st.selectbox(
            "Footprint shown on the map",
            list(target_matrix.algorithms),
            index=max(
                range(len(target_matrix.algorithms)),
                key=lambda index: min(
                    counts[target_matrix.algorithms[index]].good,
                    counts[target_matrix.algorithms[index]].not_good,
                ),
            ),
            help="By default the algorithm with the most instances on both sides "
            "(good and not good), which is where a footprint says most.",
        )
        footprint = footprints[shown_algorithm]
        labels = target_matrix.column(shown_algorithm)
        map_figure = go.Figure()
        for corners in footprint.triangles:
            xs = [corner[0] for corner in corners] + [corners[0][0]]
            ys = [corner[1] for corner in corners] + [corners[0][1]]
            map_figure.add_trace(
                go.Scatter(
                    x=xs, y=ys, mode="lines", fill="toself",
                    fillcolor="rgba(22, 163, 74, 0.18)",
                    line={"width": 0.5, "color": "rgba(22, 163, 74, 0.5)"},
                    hoverinfo="skip", showlegend=False,
                )
            )
        point_names = list(target_matrix.instances)
        for value, name, colour, symbol in (
            (True, "good", "#16a34a", "circle"),
            (False, "not good", "#dc2626", "x"),
            (None, "unknown", "#94a3b8", "circle-open"),
        ):
            members = [index for index, label in enumerate(labels) if label is value]
            if not members:
                continue
            map_figure.add_trace(
                go.Scatter(
                    x=[coordinates[index][0] for index in members],
                    y=[coordinates[index][1] for index in members],
                    mode="markers",
                    name=name,
                    text=[point_names[index] for index in members],
                    hovertemplate="%{text}<extra>" + name + "</extra>",
                    marker={"size": 12, "color": colour, "symbol": symbol,
                            "line": {"width": 1, "color": "white"}},
                )
            )
        map_figure.update_layout(
            height=600,
            title=f"{shown_algorithm}: {chosen_target.label.lower()}",
            xaxis_title="Z1 (PILOT)" if use_pilot
            else f"PC1 ({pca_result.explained_variance_ratio[0]:.1%} variance)",
            yaxis_title="Z2 (PILOT)" if use_pilot
            else f"PC2 ({pca_result.explained_variance_ratio[1]:.1%} variance)",
            legend_title_text="Instance",
        )
        st.plotly_chart(map_figure, width="stretch")

        matilda = build_matilda_metadata(
            point_names,
            [source.group for source in sources],
            feature_table,
            outcome_analysis,
        )
        download_1, download_2 = st.columns(2)
        with download_1:
            st.download_button(
                "Labels for this target (CSV)",
                data=pd.DataFrame(target_matrix.rows()).to_csv(index=False),
                file_name=f"instancelab_labels_{chosen_target.id}.csv",
                mime="text/csv",
                width="stretch",
            )
        with download_2:
            st.download_button(
                "MATILDA / ISA toolkit metadata.csv",
                data=matilda.to_csv(),
                file_name="metadata.csv",
                mime="text/csv",
                width="stretch",
                help="Instances, all features and performance relative to the best "
                "score (0 for a timeout, failure or invalid solution), for the "
                "official Instance Space Analysis toolkit and MATILDA.",
            )
        if matilda.left_out_algorithms:
            st.caption(
                "Left out of metadata.csv because some pairs were never run: "
                + ", ".join(matilda.left_out_algorithms)
            )

with explanations_tab:
    st.subheader("Which characteristics go with good performance")
    st.caption(
        "For one definition of good performance: the AUC of each feature is the "
        "chance that an instance where the algorithm is good has a higher value "
        "than one where it is not (0.5 = no separation; near 1 or 0 = strong). "
        "The prediction check trains a small regularized logistic regression per "
        "algorithm and tests it on held-out road networks: all variants of one "
        "city or synthetic base are held out together, so no city is seen in "
        "training and testing. The baseline always predicts the majority class "
        "(balanced accuracy 0.5). With 39 instances from 15 networks this checks "
        "whether the features carry the signal; it is not a deployable predictor."
    )
    if not outcome_analysis.algorithms:
        st.info("No run outcomes are available for the selected instance sets.")
    else:
        explanation_targets = {target.label: target for target in TARGETS}
        explanation_target = explanation_targets[
            st.selectbox(
                "What counts as good",
                list(explanation_targets),
                key="explanation_target",
            )
        ]
        explanation_matrix = build_target_matrix(outcome_analysis, explanation_target.id)
        networks = [source.network for source in sources]
        try:
            holdout = predict_by_network(feature_table, explanation_matrix, networks)
            effects = feature_effects(feature_table, explanation_matrix)
        except ValueError as error:
            st.error(f"Explanations could not be computed: {error}")
        else:
            st.markdown("**Prediction on held-out road networks**")
            st.dataframe(
                pd.DataFrame([result.row() for result in holdout]).round(3),
                hide_index=True,
                width="stretch",
            )
            effect_frame = pd.DataFrame(
                [
                    {"feature": e.feature, "algorithm": e.algorithm, "auc": e.auc}
                    for e in effects
                    if e.auc is not None
                ]
            )
            if not effect_frame.empty:
                st.markdown("**Feature AUC per algorithm**")
                effect_matrix = effect_frame.pivot(
                    index="feature", columns="algorithm", values="auc"
                )
                effect_figure = px.imshow(
                    effect_matrix,
                    color_continuous_scale="RdBu",
                    zmin=0.0,
                    zmax=1.0,
                    aspect="auto",
                    text_auto=".2f",
                    labels={"color": "AUC"},
                )
                effect_figure.update_layout(
                    height=max(420, 30 * len(effect_matrix) + 140),
                    xaxis={"side": "top", "tickangle": -35, "title": None},
                    yaxis_title=None,
                )
                st.plotly_chart(effect_figure, width="stretch")
            st.caption(
                "On the current class data, the four synthetic instances B–E are "
                "'not finished' for most solvers because their published solutions "
                "became invalid when the class lowered T. Time-pressure features "
                "explain those cases trivially; see Data provenance."
            )

    st.subheader("Performance-aware projection (PILOT)")
    if pilot_result is None:
        st.info(
            "PILOT needs at least one algorithm with varying performance on every "
            f"selected instance. {pilot_error or ''}"
        )
    else:
        st.caption(
            "A simplified, analytic version of PILOT, the projection of Instance "
            "Space Analysis: two axes chosen so that they linearly reconstruct both "
            "the standardized PCA inputs and the relative performance of every "
            "algorithm. R² is the share of each block's variance a linear map from "
            "the 2D coordinates recovers. PCA keeps more feature variance; PILOT "
            "trades some of it for performance."
        )
        quality_rows = [pilot_result.quality]
        if pilot_result.pca_quality is not None:
            quality_rows.insert(0, pilot_result.pca_quality)
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "projection": quality.projection,
                        "feature R²": quality.feature_r2,
                        "performance R²": quality.performance_r2,
                    }
                    for quality in quality_rows
                ]
            ).round(3),
            hide_index=True,
            width="stretch",
        )
        pilot_frame = pd.DataFrame(
            {
                "name": [source.name for source in sources],
                "group": [source.group for source in sources],
                "z1": [point[0] for point in pilot_result.coordinates],
                "z2": [point[1] for point in pilot_result.coordinates],
            }
        )
        pilot_figure = px.scatter(
            pilot_frame,
            x="z1",
            y="z2",
            color="group",
            symbol="group",
            hover_name="name",
            color_discrete_map=SET_COLORS,
            symbol_map=SET_SYMBOLS,
            labels={"z1": "Z1 (PILOT)", "z2": "Z2 (PILOT)", "group": "Instance set"},
        )
        pilot_figure.for_each_trace(
            lambda trace: trace.update(name=SET_LABELS.get(trace.name, trace.name))
        )
        pilot_figure.update_traces(marker={"size": 12, "line": {"width": 1, "color": "white"}})
        pilot_figure.update_layout(height=560)
        st.plotly_chart(pilot_figure, width="stretch")
        st.markdown("**Projection weights** (Z = weights × standardized features)")
        st.dataframe(
            pd.DataFrame(pilot_result.loading_rows()).round(4),
            hide_index=True,
            width="stretch",
        )
        if pilot_result.left_out_algorithms:
            st.caption(
                "Left out of PILOT because their relative performance is constant: "
                + ", ".join(pilot_result.left_out_algorithms)
            )

with recommendation_tab:
    st.subheader("Which algorithm to use on a new instance")
    st.caption(
        "For every algorithm InstanceLab estimates the chance that it is good on "
        "the instance: with the logistic model of the Explanations tab when the "
        "algorithm has at least three good and three not-good reference "
        "instances, otherwise with its track record. The algorithm with the "
        "highest chance is recommended. The most similar reference instances "
        "show what the recommendation rests on."
    )
    if not outcome_analysis.algorithms:
        st.info("No run outcomes are available for the selected instance sets.")
    else:
        recommendation_targets = {target.label: target for target in TARGETS}
        recommendation_target = recommendation_targets[
            st.selectbox(
                "What counts as good",
                list(recommendation_targets),
                key="recommendation_target",
            )
        ]
        recommendation_matrix = build_target_matrix(
            outcome_analysis, recommendation_target.id
        )
        recommendation_networks = [source.network for source in sources]
        try:
            recommender = fit_recommender(
                feature_table, recommendation_matrix, recommendation_networks
            )
            evaluation = evaluate_by_network(
                feature_table, recommendation_matrix, recommendation_networks
            )
        except ValueError as error:
            st.error(f"The recommender could not be built: {error}")
        else:
            def show_recommendation(result, actual=None):
                best = result.chances[0]
                st.success(
                    f"Recommended: **{best.algorithm}**. Estimated chance that it is "
                    f"good: {best.probability:.0%} (from its {best.method})."
                )
                if not result.familiar:
                    st.warning(
                        "This instance is farther from every reference instance than "
                        "the known road networks are from each other. The "
                        "recommendation is an extrapolation; treat it with caution."
                    )
                ranking = pd.DataFrame(result.rows())
                if actual is not None:
                    ranking["actually_good"] = [
                        actual.get(name) for name in ranking["algorithm"]
                    ]
                st.dataframe(ranking.round(3), hide_index=True, width="stretch")
                st.markdown("**Most similar reference instances**")
                st.dataframe(
                    pd.DataFrame(result.neighbour_rows()).round(3),
                    hide_index=True,
                    width="stretch",
                )

            st.markdown("**Your instance**")
            if uploaded_table is None:
                st.info(
                    "Upload a valid CLIPP text file in the sidebar (Add one instance) "
                    "to get a recommendation for it."
                )
            else:
                uploaded_result = recommend(recommender, uploaded_table)
                st.write(f"Instance: `{uploaded_name}`")
                show_recommendation(uploaded_result)
                if pilot_result is not None:
                    uploaded_point = pilot_result.project(uploaded_table)[0]
                    map_frame = pd.DataFrame(
                        {
                            "z1": [point[0] for point in pilot_result.coordinates],
                            "z2": [point[1] for point in pilot_result.coordinates],
                            "instance": [source.name for source in sources],
                            "recommended algorithm good": [
                                "yes" if label else "no" if label is False else "unknown"
                                for label in recommendation_matrix.column(
                                    uploaded_result.algorithm
                                )
                            ],
                        }
                    )
                    map_figure = px.scatter(
                        map_frame,
                        x="z1",
                        y="z2",
                        color="recommended algorithm good",
                        hover_name="instance",
                        color_discrete_map={
                            "yes": "#2563eb",
                            "no": "#dc2626",
                            "unknown": "#9ca3af",
                        },
                    )
                    map_figure.add_trace(
                        go.Scatter(
                            x=[uploaded_point[0]],
                            y=[uploaded_point[1]],
                            mode="markers+text",
                            text=[uploaded_name],
                            textposition="top center",
                            marker={"symbol": "star", "size": 18, "color": "#7c3aed"},
                            name="your instance",
                        )
                    )
                    map_figure.update_layout(
                        height=480, xaxis_title="PILOT z1", yaxis_title="PILOT z2"
                    )
                    st.markdown(
                        f"**Where it lies on the PILOT map** (colour: is "
                        f"{uploaded_result.algorithm} good on the reference instances)"
                    )
                    st.plotly_chart(map_figure, width="stretch")

            st.markdown("**Try it on a reference instance**")
            st.caption(
                "The recommender is rebuilt without the chosen instance's road "
                "network, so it has never seen that city or synthetic base, and its "
                "choice is compared with what actually happened."
            )
            trial_name = st.selectbox(
                "Reference instance",
                list(outcome_analysis.instances),
                key="recommendation_trial",
            )
            show_recommendation(
                recommend_held_out(
                    feature_table,
                    recommendation_matrix,
                    recommendation_networks,
                    trial_name,
                ),
                actual=dict(
                    zip(
                        recommendation_matrix.algorithms,
                        recommendation_matrix.labels[
                            recommendation_matrix.instances.index(trial_name)
                        ],
                        strict=True,
                    )
                ),
            )

            st.markdown("**How often is the recommendation right?**")
            st.caption(
                f"Every one of the {evaluation.networks} road networks is held out in "
                "turn; the recommender is built from the others and chooses an "
                "algorithm for each held-out instance. Hit rate = share of instances "
                "where the chosen algorithm was good. With few instances a "
                "difference of one or two instances moves the rate by several points."
            )
            summary = pd.DataFrame(evaluation.summary_rows())
            summary["instances"] = len(evaluation.choices)
            st.dataframe(summary.round(3), hide_index=True, width="stretch")
            with st.expander("Choice per held-out instance"):
                st.dataframe(
                    pd.DataFrame(evaluation.rows()), hide_index=True, width="stretch"
                )

with provenance_tab:
    st.subheader("Instance sets")
    all_sources = analysis["all_sources"]
    all_failures = analysis["all_failures"]
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "set": definition.label,
                    "selected": definition.id in selected_sets,
                    "valid instances": sum(
                        1 for source in all_sources if source.group == definition.id
                    ),
                    "failed validation": sum(
                        1 for failure in all_failures if failure.source.group == definition.id
                    ),
                    "input": f"data/input/{definition.input_pattern}",
                    "solutions": "data/output/"
                    + (f"{definition.output_root}/" if definition.output_root else "")
                    + "<algorithm>/" + definition.solution_template,
                    "description": definition.description,
                }
                for definition in INSTANCE_SETS
            ]
        ),
        hide_index=True,
        width="stretch",
    )
    if all_failures:
        st.warning(
            f"{len(all_failures)} instance file(s) failed validation and are "
            "excluded everywhere."
        )
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "instance": failure.source.name,
                        "set": SET_LABELS.get(failure.source.group, failure.source.group),
                        "reason": failure.reason,
                    }
                    for failure in all_failures
                ]
            ),
            hide_index=True,
            width="stretch",
        )
    if analysis["unrecognized_files"]:
        st.warning(
            "Instance-like files that no registered instance set describes. "
            "Add their conventions to `instancelab.adapters.instance_sets` to "
            "include them."
        )
        st.write([str(path) for path in analysis["unrecognized_files"]])
    if analysis["excluded_folders"]:
        st.caption("Result folders deliberately kept out of every comparison:")
        for folder, reason in analysis["excluded_folders"]:
            st.write(f"- `{folder.name}`: {reason}")

    st.subheader("Evidence conflicts")
    st.caption(
        "Disagreements between solution files and run logs, or between logs. "
        "Errors change what a number means and should be resolved with the "
        "class; info rows are expected differences such as one run timing out "
        "under a 15-minute cap while another published a solution."
    )
    if run_conflicts:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "severity": conflict.severity,
                        "kind": conflict.kind,
                        "instance": conflict.instance,
                        "algorithm": conflict.algorithm,
                        "detail": conflict.detail,
                    }
                    for conflict in sorted(
                        run_conflicts,
                        key=lambda item: (item.severity != "error", item.kind, item.instance),
                    )
                ]
            ),
            hide_index=True,
            width="stretch",
        )
    else:
        st.success("No conflicting evidence for the selected instance sets.")

    st.subheader("Run logs")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "log": log.path,
                    "rows used": log.used_rows,
                    "rows not used": log.skipped_rows,
                    "time cap (s)": log.time_limit_seconds,
                    "note": log.reason or log.time_limit_note,
                }
                for log in analysis["logs"]
            ]
        ),
        hide_index=True,
        width="stretch",
    )
    if analysis["row_issues"]:
        with st.expander(f"{len(analysis['row_issues'])} log row(s) not used"):
            for issue in analysis["row_issues"]:
                st.write(issue)

