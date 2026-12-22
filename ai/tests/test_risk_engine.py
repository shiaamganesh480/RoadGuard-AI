import unittest

from ai.risk_analysis.risk_engine import RiskEngine


class RiskEngineTests(unittest.TestCase):
    def setUp(self):
        self.engine = RiskEngine({
            "weights": {
                "class_prior": 0.30,
                "confidence": 0.20,
                "box_area": 0.15,
                "road_center": 0.15,
                "relative_nearness": 0.10,
                "repeated_observations": 0.10,
            },
            "thresholds": {"medium": 0.34, "high": 0.67},
            "class_priors": {"pothole": 0.8},
        })

    def test_available_signals_are_renormalized_without_depth(self):
        result = self.engine.assess("pothole", 0.9, (300, 300, 500, 450), (1280, 720))
        self.assertGreaterEqual(result.score, 0)
        self.assertLessEqual(result.score, 1)
        self.assertIn("relative depth unavailable", " ".join(result.reasons))

    def test_confirmed_high_severity_sets_a_floor(self):
        result = self.engine.assess("unknown", 0.1, (0, 0, 10, 10), (640, 480), user_confirmed_severity="high")
        self.assertEqual(result.level, "High")

    def test_invalid_box_is_rejected(self):
        with self.assertRaises(ValueError):
            self.engine.assess("pothole", 0.7, (20, 30, 10, 40), (640, 480))


if __name__ == "__main__":
    unittest.main()
