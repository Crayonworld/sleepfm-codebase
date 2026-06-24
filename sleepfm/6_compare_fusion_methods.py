import argparse
import math
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd


METHOD_REPORTS = [
    ("combined_logistic", "combined_class_report.pickle"),
    ("gated_fusion", "fusion_head_class_report.pickle"),
    ("mlp_gated_fusion", "mlp_fusion_head_class_report.pickle"),
    ("transformer_fusion", "transformer_fusion_class_report.pickle"),
]

OUTPUT_COLUMNS = [
    "method",
    "accuracy",
    "macro_f1",
    "weighted_f1",
    "macro_auroc",
    "macro_auprc",
    "apnea_precision",
    "apnea_recall",
    "apnea_f1",
    "apnea_auroc",
    "apnea_auprc",
]


def resolve_output_dir(dataset_dir, output_file):
    output_path = Path(output_file)
    if output_path.is_absolute():
        return output_path
    return Path(dataset_dir) / output_path


def load_pickle(path):
    with path.open("rb") as f:
        return pickle.load(f)


def parse_metric(value):
    if value is None:
        return np.nan
    if isinstance(value, (int, float, np.number)):
        value = float(value)
        return value if math.isfinite(value) else np.nan
    if isinstance(value, str):
        match = re.search(r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?", value)
        if match:
            return float(match.group(0))
    return np.nan


def nested_metric(report, section, key):
    section_value = report.get(section, {})
    if isinstance(section_value, dict):
        return parse_metric(section_value.get(key))
    return np.nan


def summarize_report(method, report, apnea_label="Apnea_Hypopnea"):
    return {
        "method": method,
        "accuracy": parse_metric(report.get("accuracy")),
        "macro_f1": parse_metric(report.get("macro_f1"))
        if "macro_f1" in report
        else nested_metric(report, "macro avg", "f1-score"),
        "weighted_f1": parse_metric(report.get("weighted_f1"))
        if "weighted_f1" in report
        else nested_metric(report, "weighted avg", "f1-score"),
        "macro_auroc": nested_metric(report, "macro avg", "auroc"),
        "macro_auprc": nested_metric(report, "macro avg", "auprc"),
        "apnea_precision": nested_metric(report, apnea_label, "precision"),
        "apnea_recall": nested_metric(report, apnea_label, "recall"),
        "apnea_f1": nested_metric(report, apnea_label, "f1-score"),
        "apnea_auroc": nested_metric(report, apnea_label, "auroc"),
        "apnea_auprc": nested_metric(report, apnea_label, "auprc"),
    }


def main(args):
    output_dir = resolve_output_dir(args.dataset_dir, args.output_file)
    rows = []
    for method, report_file in METHOD_REPORTS:
        report_path = output_dir / "probs" / report_file
        if not report_path.exists():
            print(f"WARNING: missing {report_path}; skipping {method}.")
            continue
        rows.append(summarize_report(method, load_pickle(report_path)))

    tables_dir = output_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    comparison_path = tables_dir / "fusion_method_comparison.csv"
    comparison = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    comparison.to_csv(comparison_path, index=False)
    print(f"Saved comparison table to: {comparison_path}")
    if len(comparison) > 0:
        print(comparison.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare SleepFM fusion method class reports.")
    parser.add_argument("--dataset_dir", type=str, required=True, help="Path to preprocessed data")
    parser.add_argument("--output_file", type=str, required=True, help="Output directory under dataset_dir or absolute path")
    main(parser.parse_args())
