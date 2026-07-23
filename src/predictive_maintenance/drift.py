from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from .constants import CATEGORICAL_FEATURES, NUMERIC_RAW_FEATURES
from .utils import read_json, write_json


def _safe_probabilities(values: np.ndarray, epsilon: float = 1e-6) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    values = np.clip(values, epsilon, None)
    return values / values.sum()


def population_stability_index(
    reference: np.ndarray,
    current: np.ndarray,
    bins: int = 10,
) -> float:
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    reference = reference[np.isfinite(reference)]
    current = current[np.isfinite(current)]
    if len(reference) == 0 or len(current) == 0:
        return float("nan")
    quantiles = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(quantiles) < 3:
        return 0.0
    quantiles[0] = -np.inf
    quantiles[-1] = np.inf
    ref_counts, _ = np.histogram(reference, bins=quantiles)
    cur_counts, _ = np.histogram(current, bins=quantiles)
    ref_pct = _safe_probabilities(ref_counts)
    cur_pct = _safe_probabilities(cur_counts)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def categorical_psi(reference: pd.Series, current: pd.Series) -> float:
    reference = reference.astype(str).fillna("<missing>")
    current = current.astype(str).fillna("<missing>")
    categories = sorted(set(reference.unique()) | set(current.unique()))
    ref_pct = _safe_probabilities(reference.value_counts().reindex(categories, fill_value=0).values)
    cur_pct = _safe_probabilities(current.value_counts().reindex(categories, fill_value=0).values)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def drift_level(psi: float) -> str:
    if not np.isfinite(psi):
        return "unknown"
    if psi < 0.10:
        return "stable"
    if psi < 0.25:
        return "moderate"
    return "significant"


def create_reference_profile(frame: pd.DataFrame, path: str | Path) -> dict[str, Any]:
    profile: dict[str, Any] = {"numeric": {}, "categorical": {}}
    for column in NUMERIC_RAW_FEATURES:
        series = pd.to_numeric(frame[column], errors="coerce").dropna()
        profile["numeric"][column] = {
            "values": series.astype(float).tolist(),
            "mean": float(series.mean()),
            "std": float(series.std(ddof=0)),
            "min": float(series.min()),
            "max": float(series.max()),
        }
    for column in CATEGORICAL_FEATURES:
        counts = frame[column].astype(str).value_counts(normalize=True)
        profile["categorical"][column] = counts.to_dict()
    write_json(profile, path)
    return profile


def compare_to_reference(current: pd.DataFrame, reference_profile: dict[str, Any]) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    for column in NUMERIC_RAW_FEATURES:
        reference_values = np.asarray(reference_profile["numeric"][column]["values"], dtype=float)
        current_values = pd.to_numeric(current[column], errors="coerce").dropna().to_numpy(dtype=float)
        psi = population_stability_index(reference_values, current_values)
        ks_stat, ks_p = ks_2samp(reference_values, current_values) if len(current_values) else (np.nan, np.nan)
        results.append({
            "feature": column,
            "kind": "numeric",
            "psi": float(psi),
            "drift_level": drift_level(psi),
            "ks_statistic": float(ks_stat),
            "ks_p_value": float(ks_p),
        })
    for column in CATEGORICAL_FEATURES:
        ref_dist = reference_profile["categorical"][column]
        categories = []
        for value, fraction in ref_dist.items():
            categories.extend([value] * max(int(round(float(fraction) * 10000)), 1))
        psi = categorical_psi(pd.Series(categories), current[column])
        results.append({
            "feature": column,
            "kind": "categorical",
            "psi": float(psi),
            "drift_level": drift_level(psi),
        })
    significant = sum(item["drift_level"] == "significant" for item in results)
    moderate = sum(item["drift_level"] == "moderate" for item in results)
    return {
        "summary": {
            "rows_checked": int(len(current)),
            "features_checked": len(results),
            "significant_drift_features": significant,
            "moderate_drift_features": moderate,
            "dataset_status": "drift_detected" if significant else ("watch" if moderate else "stable"),
        },
        "features": results,
    }


def generate_html_report(report: dict[str, Any], path: str | Path) -> Path:
    rows = []
    for item in report["features"]:
        rows.append(
            "<tr>"
            f"<td>{html.escape(item['feature'])}</td>"
            f"<td>{html.escape(item['kind'])}</td>"
            f"<td>{item['psi']:.4f}</td>"
            f"<td>{html.escape(item['drift_level'])}</td>"
            f"<td>{item.get('ks_p_value', '')}</td>"
            "</tr>"
        )
    document = f"""<!doctype html>
<html><head><meta charset='utf-8'><title>Data Drift Report</title>
<style>body{{font-family:Arial;margin:2rem;max-width:1100px}}table{{border-collapse:collapse;width:100%}}th,td{{border:1px solid #ddd;padding:.6rem;text-align:left}}th{{background:#f3f3f3}}code{{background:#f6f6f6;padding:.15rem}}</style></head>
<body><h1>Smart Factory Data Drift Report</h1>
<p><strong>Status:</strong> {html.escape(report['summary']['dataset_status'])}</p>
<p>Rows checked: {report['summary']['rows_checked']} | Significant features: {report['summary']['significant_drift_features']} | Moderate features: {report['summary']['moderate_drift_features']}</p>
<table><thead><tr><th>Feature</th><th>Kind</th><th>PSI</th><th>Level</th><th>KS p-value</th></tr></thead><tbody>{''.join(rows)}</tbody></table>
<p>PSI interpretation used here: &lt;0.10 stable, 0.10–0.25 moderate, &gt;=0.25 significant.</p></body></html>"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(document, encoding="utf-8")
    return path


def load_reference_profile(path: str | Path) -> dict[str, Any]:
    return read_json(path)
