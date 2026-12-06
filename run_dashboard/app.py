from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
from typing import Any

import pandas as pd
from flask import Flask, abort, render_template, request, send_file


APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
RUNS_DIR = PROJECT_ROOT / "artifacts" / "runs"

app = Flask(__name__)


def read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def parse_timestamp(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def format_timestamp(value: str | None) -> str:
    timestamp = parse_timestamp(value)
    return timestamp.astimezone().strftime("%d/%m/%Y %H:%M") if timestamp else "-"


def format_duration(seconds: Any) -> str:
    if seconds is None:
        return "-"
    try:
        seconds = float(seconds)
    except (TypeError, ValueError):
        return "-"
    if seconds < 60:
        return f"{seconds:.1f}s"
    return f"{seconds / 60:.1f} min"


def model_rows(run_dir: Path) -> list[dict[str, Any]]:
    metrics_path = run_dir / "results" / "metrics" / "nested_cv_fold_metrics.csv"
    if not metrics_path.exists():
        metrics_path = run_dir / "results" / "fold_metrics.csv"
    if not metrics_path.exists():
        return []

    try:
        metrics = pd.read_csv(metrics_path)
        metric_names = [
            "roc_auc",
            "average_precision",
            "balanced_accuracy",
            "sensitivity",
            "specificity",
            "f1",
        ]
        available = [name for name in metric_names if name in metrics]
        if not available or "model" not in metrics:
            return []
        summary = metrics.groupby("model", as_index=False)[available].mean()
        rows = summary.to_dict(orient="records")
        for row in rows:
            row["model"] = str(row["model"])
        return sorted(rows, key=lambda row: row.get("balanced_accuracy", 0), reverse=True)
    except (OSError, ValueError, KeyError, pd.errors.ParserError):
        return []


COMPARISON_METRICS = {
    "balanced_accuracy": "Balanced accuracy",
    "roc_auc": "ROC-AUC",
    "sensitivity": "Sensibilità",
    "specificity": "Specificità",
    "average_precision": "Average precision",
    "f1": "F1",
    "brier_score": "Brier score",
}


def comparison_rows(runs: list[dict[str, Any]], *, source: str) -> list[dict[str, Any]]:
    """Load either subject-aggregated OOF metrics or outer-fold summaries."""
    rows: list[dict[str, Any]] = []
    for run in runs:
        run_dir = run["path"]
        metrics_path = run_dir / "results" / "evaluation" / "tables" / "aggregated_oof_metrics.csv"
        intervals_path = run_dir / "results" / "evaluation" / "tables" / "bootstrap_confidence_intervals.csv"
        try:
            if source == "oof":
                if not metrics_path.exists():
                    continue
                metrics = pd.read_csv(metrics_path)
                intervals = pd.read_csv(intervals_path) if intervals_path.exists() else pd.DataFrame()
                model_summaries = [
                    {
                        "model": str(model.get("model", "")),
                        "values": model,
                        "stds": {},
                    }
                    for model in metrics.to_dict(orient="records")
                ]
            else:
                fallback = run_dir / "results" / "fold_metrics.csv"
                if not fallback.exists():
                    fallback = run_dir / "results" / "metrics" / "nested_cv_fold_metrics.csv"
                if not fallback.exists():
                    continue
                fold_metrics = pd.read_csv(fallback)
                metric_columns = [name for name in COMPARISON_METRICS if name in fold_metrics]
                if "model" not in fold_metrics or not metric_columns:
                    continue
                grouped = fold_metrics.groupby("model")[metric_columns]
                means = grouped.mean()
                stds = grouped.std(ddof=1)
                model_summaries = [
                    {
                        "model": str(model_name),
                        "values": means.loc[model_name].to_dict(),
                        "stds": stds.loc[model_name].to_dict(),
                    }
                    for model_name in means.index
                ]
                intervals = pd.DataFrame()
        except (OSError, ValueError, pd.errors.ParserError):
            continue

        configuration = run["metadata"].get("configuration", {})
        feature_config = configuration.get("features", {})
        validation = configuration.get("validation", {})
        outer_folds = validation.get("n_splits", run["metadata"].get("validation_config", {}).get("outer_n_splits", "—"))
        outer_repeats = validation.get("n_repeats", run["metadata"].get("validation_config", {}).get("outer_n_repeats", 1))
        outer_folds_label = f"{outer_folds} × {outer_repeats}" if outer_folds != "—" else "—"
        for model in model_summaries:
            model_name = model["model"]
            if not intervals.empty and {"model", "metric"}.issubset(intervals.columns):
                model_intervals = intervals.loc[intervals["model"].astype(str) == model_name]
            else:
                model_intervals = pd.DataFrame()
            for metric, label in COMPARISON_METRICS.items():
                value = model["values"].get(metric)
                if value is None or pd.isna(value):
                    continue
                interval = model_intervals.loc[model_intervals["metric"] == metric] if not model_intervals.empty else pd.DataFrame()
                ci_lower = float(interval.iloc[0]["ci_lower"]) if not interval.empty and pd.notna(interval.iloc[0].get("ci_lower")) else None
                ci_upper = float(interval.iloc[0]["ci_upper"]) if not interval.empty and pd.notna(interval.iloc[0].get("ci_upper")) else None
                rows.append({
                    "run_id": run["run_id"],
                    "status": run["status"],
                    "started_at": run["started_at"],
                    "model": model_name,
                    "metric": metric,
                    "metric_label": label,
                    "value": float(value),
                    "ci_lower": ci_lower,
                    "ci_upper": ci_upper,
                    "metric_std": float(model["stds"][metric]) if pd.notna(model["stds"].get(metric)) else None,
                    "metric_source": "OOF aggregata per soggetto" if source == "oof" else "Media fold outer",
                    "n_subjects": model["values"].get("n_subjects", run["n_subjects"]),
                    "n_features": run["n_features"],
                    "unit": feature_config.get("aggregation_unit", "—"),
                    "strategy": validation.get("strategy", "legacy"),
                    "outer_folds": outer_folds_label,
                    **run["filter_values"],
                })
    return rows


def filter_options(rows: list[dict[str, Any]], key: str) -> list[str]:
    values: set[str] = set()
    for row in rows:
        raw = row[key]
        candidates = raw if isinstance(raw, (list, tuple, set)) else [raw]
        values.update(str(value) for value in candidates if value and value != "—")
    return sorted(values)


def run_images(run_dir: Path, folder: str) -> list[dict[str, str]]:
    """List PNG figures from the run-local quality or evaluation output."""
    candidates = {
        "quality": [run_dir / "quality" / "figures"],
        "evaluation": [
            run_dir / "results" / "evaluation" / "figures",
            run_dir / "evaluation" / "figures",  # legacy run layout
        ],
    }.get(folder, [])
    images: list[dict[str, str]] = []
    for directory in candidates:
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.png")):
            images.append(
                {
                    "title": path.stem.replace("_", " ").capitalize(),
                    "path": path.relative_to(run_dir).as_posix(),
                }
            )
    return images

def run_record(run_dir: Path) -> dict[str, Any]:
    metadata = read_json(run_dir / "metadata.json")
    subjects = metadata.get("subjects", {})
    configuration = metadata.get("configuration", {})
    spatial_levels = configuration.get("resolved_features", {}).get(
        "spatial_levels", configuration.get("features", {}).get("spatial_levels", [])
    )
    feature_config = configuration.get("features", {})
    resolved_features = configuration.get("resolved_features", {})

    def display_values(values: Any) -> str:
        if not values:
            return "—"
        if isinstance(values, (list, tuple)):
            return ", ".join(str(value) for value in values)
        return str(values)

    preview = [
        ("Unità osservazionale", feature_config.get("aggregation_unit", "—")),
        ("Statistiche", display_values(feature_config.get("statistics"))),
        ("Condizioni", display_values(feature_config.get("condition_views"))),
        (
            "Famiglie",
            display_values(resolved_features.get("feature_families", feature_config.get("feature_families"))),
        ),
        ("Misure", display_values(resolved_features.get("measures", feature_config.get("measures")))),
        ("Posizioni", display_values(spatial_levels)),
    ]
    return {
        "run_id": metadata.get("run_id", run_dir.name),
        "status": metadata.get("status", "unknown"),
        "started_at": format_timestamp(metadata.get("started_at_utc")),
        "finished_at": format_timestamp(metadata.get("finished_at_utc")),
        "duration": format_duration(metadata.get("duration_seconds")),
        "n_subjects": subjects.get("n_subjects", "-"),
        "n_ms": subjects.get("group_counts", {}).get("ms", "-"),
        "n_hc": subjects.get("group_counts", {}).get("hc", "-"),
        "n_features": metadata.get("feature_matrix", {}).get("n_features", "—"),
        "metadata": metadata,
        "models": model_rows(run_dir),
        "spatial_levels": spatial_levels,
        "filter_values": {
            "conditions": feature_config.get("condition_views", []),
            "families": resolved_features.get("feature_families", feature_config.get("feature_families", [])),
            "measures": resolved_features.get("measures", feature_config.get("measures", [])),
            "spatial": spatial_levels,
            "statistics": feature_config.get("statistics", []),
        },
        "preview": preview,
        "quality_images": run_images(run_dir, "quality"),
        "evaluation_images": run_images(run_dir, "evaluation"),
        "path": run_dir,
    }


def all_runs() -> list[dict[str, Any]]:
    if not RUNS_DIR.exists():
        return []
    run_dirs = [path for path in RUNS_DIR.iterdir() if path.is_dir() and path.name.startswith("run_")]
    return sorted((run_record(path) for path in run_dirs), key=lambda run: run["started_at"], reverse=True)


def get_run_or_404(run_id: str) -> dict[str, Any]:
    if not run_id.startswith("run_"):
        abort(404)
    run_dir = RUNS_DIR / run_id
    if not run_dir.is_dir() or run_dir.parent != RUNS_DIR:
        abort(404)
    return run_record(run_dir)


@app.template_filter("metric")
def metric(value: Any) -> str:
    try:
        return f"{float(value):.3f}"
    except (TypeError, ValueError):
        return "-"


@app.route("/")
def index():
    runs = all_runs()
    completed = sum(run["status"] == "completed" for run in runs)
    failed = sum(run["status"] == "failed" for run in runs)
    return render_template(
        "index.html",
        runs=runs,
        completed=completed,
        failed=failed,
        total=len(runs),
        project_root=PROJECT_ROOT.name,
    )


def comparison_page(*, source: str):
    runs = all_runs()
    all_rows = comparison_rows(runs, source=source)
    page_endpoint = "comparison" if source == "oof" else "fold_comparison"
    metric = request.args.get("metric", "balanced_accuracy")
    if metric not in COMPARISON_METRICS:
        metric = "balanced_accuracy"
    selected_model = request.args.get("model", "")
    selected_values = {
        "unit": request.args.get("unit", ""),
        "strategy": request.args.get("strategy", ""),
        "conditions": request.args.get("conditions", ""),
        "spatial": request.args.get("spatial", ""),
        "families": request.args.get("families", ""),
        "measures": request.args.get("measures", ""),
        "statistics": request.args.get("statistics", ""),
    }
    filtered = [
        row for row in all_rows
        if row["metric"] == metric
        and (not selected_model or row["model"] == selected_model)
        and all(not selected_values[key] or selected_values[key] in row[key] for key in selected_values)
    ]
    filtered.sort(key=lambda row: row["value"], reverse=(metric != "brier_score"))
    chart_rows = filtered[:40]
    for row in chart_rows:
        row["plot_left"] = max(0.0, min(100.0, row["value"] * 100))
        if source == "oof":
            spread_low = row["ci_lower"] if row["ci_lower"] is not None else row["value"]
            spread_high = row["ci_upper"] if row["ci_upper"] is not None else row["value"]
        else:
            spread = row["metric_std"] or 0.0
            spread_low = max(0.0, row["value"] - spread)
            spread_high = min(1.0, row["value"] + spread)
        row["ci_left"] = max(0.0, min(100.0, spread_low * 100))
        row["ci_width"] = max(0.0, min(100.0, spread_high * 100) - row["ci_left"])

    return render_template(
        "comparison.html",
        source=source,
        page_endpoint=page_endpoint,
        rows=filtered,
        chart_rows=chart_rows,
        metric=metric,
        metric_label=COMPARISON_METRICS[metric],
        selected_model=selected_model,
        selected_values=selected_values,
        models=sorted({row["model"] for row in all_rows}),
        options={key: filter_options(all_rows, key) for key in selected_values},
        metric_options=COMPARISON_METRICS,
        total_runs=len(runs),
        completed_runs=sum(run["status"] == "completed" for run in runs),
        failed_runs=sum(run["status"] == "failed" for run in runs),
        runs_with_metrics=len({row["run_id"] for row in all_rows}),
    )


@app.route("/comparison")
def comparison():
    return comparison_page(source="oof")


@app.route("/fold-comparison")
def fold_comparison():
    return comparison_page(source="fold")


@app.route("/runs/<run_id>")
def run_detail(run_id: str):
    run = get_run_or_404(run_id)
    metadata = run["metadata"]
    model_catalog = metadata.get("models", [])
    inputs = metadata.get("inputs", {})
    return render_template(
        "run_detail.html",
        run=run,
        metadata=metadata,
        model_catalog=model_catalog,
        inputs=inputs,
    )


@app.route("/runs/<run_id>/files/<path:relative_path>")
def run_file(run_id: str, relative_path: str):
    get_run_or_404(run_id)
    run_dir = RUNS_DIR / run_id
    requested = (run_dir / relative_path).resolve()
    if run_dir not in requested.parents or not requested.is_file():
        abort(404)
    return send_file(requested, as_attachment=True, download_name=requested.name)


@app.route("/runs/<run_id>/images/<path:image_path>")
def run_image(run_id: str, image_path: str):
    """Serve only PNGs stored in the run's approved figure directories."""
    get_run_or_404(run_id)
    run_dir = RUNS_DIR / run_id
    requested = (run_dir / image_path).resolve()
    allowed_directories = [
        (run_dir / "quality" / "figures").resolve(),
        (run_dir / "results" / "evaluation" / "figures").resolve(),
        (run_dir / "evaluation" / "figures").resolve(),  # legacy run layout
    ]
    if (
        requested.suffix.lower() != ".png"
        or not requested.is_file()
        or not any(directory == requested.parent for directory in allowed_directories)
    ):
        abort(404)
    return send_file(requested, mimetype="image/png", as_attachment=False, max_age=0)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
