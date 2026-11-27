"""Run with: python -m unittest -v test_temporal_leakage.py

Tests use synthetic patient records and do not require the downloaded dataset.
"""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from prepare_data import STATIC_COLS, build_patient_features, prepare_data


class TestTemporalLeakage(unittest.TestCase):
    def setUp(self):
        hours = np.arange(1, 31)
        self.patient = pd.DataFrame({
            "ICULOS": hours,
            "HR": 60.0 + hours,
            "Temp": 36.0 + hours / 100,
            "Lactate": np.where(hours == 3, 2.0, np.nan),
            "EtCO2": np.nan,
            "Age": 40.0 + hours / 100,
            "Gender": 1.0,
            "Unit1": 1.0,
            "Unit2": 0.0,
            "HospAdmTime": -10.0,
            "SepsisLabel": (hours == 16).astype(int),
        })
        # Reversed rows check that features use ICU time rather than row order.
        self.patient = self.patient.iloc[::-1].reset_index(drop=True)
        self.dynamic_cols = ["HR", "Temp", "Lactate", "EtCO2"]

    def features(self, patient):
        return pd.Series(build_patient_features(patient, self.dynamic_cols))

    def test_changing_values_after_hour_12_does_not_change_features(self):
        expected = self.features(self.patient)
        changed = self.patient.copy()
        future_rows = changed["ICULOS"] > 12
        # Change every future value except the time index, including labels.
        value_cols = [c for c in changed.columns if c != "ICULOS"]
        changed.loc[future_rows, value_cols] = 999999

        pd.testing.assert_series_equal(expected, self.features(changed))
        # Check meaningful historical values, so an empty result cannot pass.
        self.assertEqual(expected["HR_last"], 72.0)
        self.assertEqual(expected["HR_mean"], 66.5)
        self.assertEqual(expected["HR_count"], 12)
        self.assertEqual(expected["HR_range"], 11.0)
        self.assertAlmostEqual(expected["Age"], 40.12)
        self.assertEqual(expected["EtCO2_missing"], 1)
        self.assertTrue(pd.isna(expected["Lactate_range"]))

    def test_deleting_rows_after_hour_12_does_not_change_features(self):
        expected = self.features(self.patient)
        history_only = self.patient.loc[self.patient["ICULOS"] <= 12].copy()

        pd.testing.assert_series_equal(expected, self.features(history_only))

    def test_full_pipeline_ignores_future_predictor_values(self):
        # Keep outcome labels and timestamps intact here: they define the
        # target and cohort, so changing them could legitimately change output.
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data_dir = root / "data"
            data_dir.mkdir()
            patient_file = data_dir / "p000001.psv"
            self.patient.to_csv(patient_file, sep="|", index=False)
            with contextlib.redirect_stdout(io.StringIO()):
                expected = prepare_data(data_dir, root / "before")

            changed = self.patient.copy()
            future_rows = changed["ICULOS"] > 12
            predictor_cols = self.dynamic_cols + STATIC_COLS
            changed.loc[future_rows, predictor_cols] = 999999
            changed.to_csv(patient_file, sep="|", index=False)
            with contextlib.redirect_stdout(io.StringIO()):
                actual = prepare_data(data_dir, root / "after")

            pd.testing.assert_frame_equal(expected, actual)
            self.assertEqual(len(actual), 1)
            self.assertEqual(actual.loc["p000001", "target"], 1)
            self.assertNotIn("SepsisLabel", actual.columns)
            self.assertNotIn("ICULOS", actual.columns)



if __name__ == "__main__":
    unittest.main()
