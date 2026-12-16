import unittest
import pandas as pd

from src.inference import load_model, predict_failure


class TestInference(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.artifact = load_model()

    def setUp(self):

        window = self.artifact["observation_window_hours"]

        self.telemetry = pd.DataFrame({
            "datetime": pd.date_range(
                "2015-11-07", periods=window, freq="h"
            ),
            "machineID": 1,
            "volt": 170.0,
            "rotate": 450.0,
            "pressure": 100.0,
            "vibration": 40.0
        })

        self.errors = pd.DataFrame(
            columns=["datetime", "machineID", "errorID"]
        )

    def test_valid_prediction(self):

        result = predict_failure(
            self.telemetry, self.errors, self.artifact
        )

        self.assertTrue(
            0 <= result["failure_probability"] <= 1
        )

        self.assertIn(result["failure_prediction"], [0, 1])

    def test_insufficient_history(self):

        with self.assertRaises(ValueError):
            predict_failure(
                self.telemetry.iloc[:-1],
                self.errors,
                self.artifact
            )

    def test_unknown_error(self):

        errors = pd.DataFrame({
            "datetime": [self.telemetry["datetime"].iloc[-1]],
            "machineID": [1],
            "errorID": ["unknown_error"]
        })

        with self.assertRaises(ValueError):
            predict_failure(
                self.telemetry, errors, self.artifact
            )


if __name__ == "__main__":
    unittest.main()



