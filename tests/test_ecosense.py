"""Offline checks for acquisition, evaluation, and the Streamlit control loop."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from ecosense.data import (
    FEATURES, ROOT, SENSORS, TARGET, TIMESTAMP, TOTAL_COST, RecordedRow, chronological_split,
)
from ecosense.experiment import evaluate
from ecosense.model import EMPTY, calibrate, fit_model
from ecosense.policy import Engine, POLICIES


def example_frame():
    rng = np.random.default_rng(17)
    y = np.tile(np.arange(4), 60)
    signals = y[:, None] + rng.normal(0, .42, (len(y), len(FEATURES)))
    frame = pd.DataFrame(signals, columns=FEATURES)
    frame[TARGET] = y
    frame[TIMESTAMP] = pd.date_range("2018-01-10", periods=len(y), freq="30s")
    return frame


class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = example_frame()
        cls.model = fit_model(cls.frame.iloc[:200])
        cls.engine = Engine(cls.model)

    def test_chronology(self):
        dates = pd.to_datetime(["2017-12-22 18:00:00", "2017-12-23 00:00:00",
                                "2017-12-23 16:30:00", "2018-01-10 00:00:00"])
        splits = chronological_split(pd.DataFrame({TIMESTAMP: dates}))
        self.assertEqual([len(frame) for frame in splits.values()], [1, 1, 1, 1])
        for before, after in zip(dates, dates[1:]):
            self.assertLess(before, after)

    def test_encoder_matches_batch(self):
        codes = self.model.encode_frame(self.frame)
        for row_index, row in enumerate(self.frame.to_dict("records")[:40]):
            for sensor in range(len(SENSORS)):
                values = RecordedRow(row).read(sensor)
                self.assertEqual(self.model.encode(sensor, values), codes[sensor][row_index])

    def test_partial_posterior_and_gain(self):
        probabilities, gains = self.engine.table[EMPTY]
        np.testing.assert_allclose(probabilities, np.exp(self.model.log_prior))
        self.assertTrue(all(gain >= 0 for gain in gains))
        for probabilities, _ in self.engine.table.values():
            self.assertAlmostEqual(sum(probabilities), 1.0)

    def test_calibration_fits_only_supplied_rows(self):
        model = fit_model(self.frame.iloc[:200])
        stats = calibrate(model, self.frame.iloc[200:])
        self.assertGreater(model.temperature, 0)
        self.assertLessEqual(stats["calibration_nll_after"], stats["calibration_nll_before"] + 1e-7)

    def test_stream_defers_reads_and_respects_budget_and_failures(self):
        reads = []

        def read(index):
            self.assertNotEqual(index, 0)
            self.assertNotIn(index, reads)
            reads.append(index)
            return RecordedRow(self.frame.iloc[0]).read(index)

        events = self.engine.events(read, budget=4, failed=(0,), confidence=1.01)
        initial, _, _ = next(events)
        self.assertEqual(reads, [])
        self.assertIsNone(initial.sensor)
        events_read = list(events)
        self.assertEqual(reads, [step.sensor for step, _, _ in events_read])
        self.assertTrue(reads)
        self.assertLessEqual(events_read[-1][0].cost, 4)
        self.assertFalse(events_read[-1][2])

    def test_zero_budget_abstains_without_reading(self):
        def read(_):
            self.fail("A sensor was read with a zero budget")

        result = self.engine.run(read, budget=0, confidence=.50)
        self.assertFalse(result.accepted)
        self.assertEqual(len(result.steps), 1)
        self.assertEqual(result.final.cost, 0)

    def test_policy_prefix_depends_only_on_prior_reads(self):
        first = RecordedRow(self.frame.iloc[0])
        second = RecordedRow(self.frame.iloc[50])
        prefix = self.engine.run(first.read, confidence=1.01).steps[1].sensor

        def read(index):
            return first.read(index) if index == prefix else second.read(index)

        baseline = self.engine.run(first.read, confidence=1.01)
        varied = self.engine.run(read, confidence=1.01)
        self.assertEqual(baseline.steps[:2], varied.steps[:2])
        self.assertEqual(baseline.steps[2].sensor, varied.steps[2].sensor)

    def test_full_acquires_every_sensor_even_at_low_threshold(self):
        result = self.engine.run(RecordedRow(self.frame.iloc[0]).read, policy="Full", confidence=.1)
        self.assertEqual({step.sensor for step in result.steps[1:]}, set(range(len(SENSORS))))
        self.assertEqual(result.final.cost, TOTAL_COST)
        self.assertTrue(result.accepted)

    def test_threshold_sweep_reproduces_operating_point(self):
        for policy in POLICIES:
            with self.subTest(policy=policy):
                result, curve = evaluate(self.engine, self.frame.iloc[-8:], policy, .8, sweep=True)
                point = next(entry for entry in curve if entry["threshold"] == .8)
                for metric in ("accuracy", "macro_f1", "coverage", "cost", "selective_risk"):
                    self.assertEqual(result[metric], point[metric])

    def test_dashboard_zero_budget_and_reset(self):
        with TemporaryDirectory() as directory:
            model_path = Path(directory) / "model.joblib"
            joblib.dump({"model": self.model}, model_path)
            with patch("ecosense.data.ARTIFACT", model_path), \
                 patch("ecosense.data.REPORT", Path(directory) / "missing.json"), \
                 patch("ecosense.data.load_data", return_value=self.frame):
                app = AppTest.from_file(str(ROOT / "app.py")).run(timeout=20)
                self.assertFalse(app.exception)
                self.assertEqual(app.metric[0].value, "Acquiring")
                app.button[1].click().run()
                self.assertFalse(app.exception)
                self.assertGreater(float(app.metric[2].value.split()[0]), 0)
                app.button[2].click().run()
                self.assertEqual(app.metric[0].value, "Acquiring")
                app.slider[1].set_value(0.0).run()
                self.assertFalse(app.exception)
                self.assertEqual(app.metric[0].value, "Abstained")
                self.assertEqual(app.metric[2].value, "0 / 0")
                app.slider[1].set_value(TOTAL_COST).run()
                app.selectbox[0].set_value("Full").run()
                app.multiselect[0].set_value(["Light"]).run()
                self.assertEqual(app.metric[3].value, "0 / 4")
                while not app.button[1].disabled:
                    app.button[1].click().run()
                self.assertEqual(app.metric[2].value, "11 / 12.5")
                self.assertEqual(app.metric[3].value, "0.0%")
                app.multiselect[0].set_value([sensor.name for sensor in SENSORS]).run()
                self.assertEqual(app.metric[3].value, "N/A")
