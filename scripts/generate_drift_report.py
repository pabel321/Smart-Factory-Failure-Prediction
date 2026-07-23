from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from predictive_maintenance.data import make_demo_dataset
from predictive_maintenance.drift import (
    compare_to_reference,
    create_reference_profile,
    generate_html_report,
    load_reference_profile,
)
from predictive_maintenance.utils import write_json


def main():
    parser = argparse.ArgumentParser(description="Generate a data drift report.")
    parser.add_argument("--current-csv")
    parser.add_argument("--reference-profile", default="models/reference_profile.json")
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--output", default="reports/drift_report.json")
    args = parser.parse_args()

    reference_path = Path(args.reference_profile)
    if args.demo:
        reference = make_demo_dataset(1200, random_state=42)
        current = make_demo_dataset(500, random_state=7)
        current["Torque [Nm]"] = current["Torque [Nm]"] + 18
        current["Air temperature [K]"] = current["Air temperature [K]"] + 4
        create_reference_profile(reference, reference_path)
    else:
        if not args.current_csv:
            parser.error("Provide --current-csv or use --demo.")
        current = pd.read_csv(args.current_csv)

    profile = load_reference_profile(reference_path)
    report = compare_to_reference(current, profile)
    output = Path(args.output)
    write_json(report, output)
    html_path = generate_html_report(report, output.with_suffix(".html"))
    print(f"JSON report: {output}")
    print(f"HTML report: {html_path}")


if __name__ == "__main__":
    main()
