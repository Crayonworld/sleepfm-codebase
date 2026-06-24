import importlib.util
import tempfile
import unittest
from pathlib import Path

import h5py
import pandas as pd


def load_utils():
    module_path = Path(__file__).resolve().parents[1] / "notebooks" / "cinc" / "cinc_data_utils.py"
    spec = importlib.util.spec_from_file_location("cinc_data_utils", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class CinCDataUtilsTests(unittest.TestCase):
    def test_parse_header_extracts_record_metadata_and_channels(self):
        utils = load_utils()
        with tempfile.TemporaryDirectory() as tmp:
            header_path = Path(tmp) / "demo.hea"
            header_path.write_text(
                "\n".join(
                    [
                        "demo 2 200 6000",
                        "demo.mat 16+24 1/uV 16 0 0 0 0 C3-M2",
                        "demo.mat 16+24 655.35(-32768)/% 16 0 0 0 0 SaO2",
                    ]
                ),
                encoding="utf-8",
            )

            parsed = utils.parse_header(header_path)

        self.assertEqual(parsed["record_id"], "demo")
        self.assertEqual(parsed["n_channels"], 2)
        self.assertEqual(parsed["sampling_rate_hz"], 200)
        self.assertEqual(parsed["n_samples"], 6000)
        self.assertEqual(parsed["channels"], ["C3-M2", "SaO2"])
        self.assertEqual(parsed["channel_units"]["C3-M2"], "1/uV")
        self.assertAlmostEqual(parsed["duration_seconds"], 30.0)

    def test_discover_records_reports_core_files_and_extra_files(self):
        utils = load_utils()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            record_dir = root / "tr00-0001"
            record_dir.mkdir()
            for suffix in [".mat", ".hea", ".arousal"]:
                (record_dir / f"tr00-0001{suffix}").write_text("", encoding="utf-8")
            (record_dir / "tr00-0001-arousal.mat").write_text("", encoding="utf-8")
            (record_dir / "tr00-0001.tmp").write_text("", encoding="utf-8")
            (root / "RECORDS").write_text("tr00-0001/\n", encoding="utf-8")

            records = utils.discover_records(root)

        self.assertEqual(len(records), 1)
        row = records.iloc[0]
        self.assertEqual(row["record_id"], "tr00-0001")
        self.assertTrue(row["has_signal_mat"])
        self.assertTrue(row["has_header"])
        self.assertTrue(row["has_wfdb_arousal"])
        self.assertTrue(row["has_arousal_mat"])
        self.assertEqual(row["extra_files"], "tr00-0001.tmp")

    def test_scan_sleep_stage_h5_counts_stages_and_quality_flags(self):
        utils = load_utils()
        with tempfile.TemporaryDirectory() as tmp:
            h5_path = Path(tmp) / "demo-arousal.mat"
            with h5py.File(h5_path, "w") as h5:
                stages = h5.create_group("data").create_group("sleep_stages")
                stages.create_dataset("wake", data=[[1, 0, 0, 0]])
                stages.create_dataset("nonrem1", data=[[0, 1, 0, 0]])
                stages.create_dataset("nonrem2", data=[[0, 0, 0, 0]])
                stages.create_dataset("nonrem3", data=[[0, 0, 0, 0]])
                stages.create_dataset("rem", data=[[0, 0, 1, 0]])
                stages.create_dataset("undefined", data=[[0, 0, 1, 0]])
            records = pd.DataFrame(
                [
                    {
                        "record_id": "demo",
                        "arousal_mat_path": str(h5_path),
                        "sampling_rate_hz": 2,
                    }
                ]
            )

            stage_df, quality_df = utils.scan_sleep_stage_h5(records, epoch_seconds=2)

        counts = dict(zip(stage_df["stage"], stage_df["sample_count"]))
        self.assertEqual(counts["wake"], 1)
        self.assertEqual(counts["nonrem1"], 1)
        self.assertEqual(counts["rem"], 1)
        self.assertEqual(counts["undefined"], 1)
        quality = quality_df.iloc[0].to_dict()
        self.assertEqual(quality["total_samples"], 4)
        self.assertEqual(quality["zero_label_samples"], 1)
        self.assertEqual(quality["multi_label_samples"], 1)

    def test_pair_interval_events_and_respiratory_classification(self):
        utils = load_utils()
        annotations = pd.DataFrame(
            [
                {"record_id": "demo", "sample": 100, "aux_note": "N2", "sampling_rate_hz": 200},
                {"record_id": "demo", "sample": 200, "aux_note": "(resp_centralapnea", "sampling_rate_hz": 200},
                {"record_id": "demo", "sample": 600, "aux_note": "resp_centralapnea)", "sampling_rate_hz": 200},
                {"record_id": "demo", "sample": 700, "aux_note": "(arousal_rera", "sampling_rate_hz": 200},
                {"record_id": "demo", "sample": 900, "aux_note": "arousal_rera)", "sampling_rate_hz": 200},
            ]
        )

        intervals, unmatched = utils.pair_interval_events(annotations)
        classified = utils.classify_respiratory_events(intervals)

        self.assertTrue(unmatched.empty)
        self.assertEqual(len(intervals), 2)
        central = classified[classified["event_label"] == "resp_centralapnea"].iloc[0]
        self.assertTrue(central["is_respiratory"])
        self.assertEqual(central["respiratory_type"], "central_apnea")
        self.assertEqual(central["duration_samples"], 400)
        self.assertAlmostEqual(central["duration_sec"], 2.0)
        rera = classified[classified["event_label"] == "arousal_rera"].iloc[0]
        self.assertFalse(rera["is_respiratory"])
        self.assertEqual(rera["respiratory_type"], "non_respiratory")


if __name__ == "__main__":
    unittest.main()
