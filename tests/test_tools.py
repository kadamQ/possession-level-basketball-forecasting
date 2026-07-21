import unittest
from unittest.mock import patch

from simulator.tools import GameTools


class GameToolsTests(unittest.TestCase):
    @patch("simulator.tools.random.uniform", return_value=0.2)
    def test_step(self, _):
        self.assertTrue(GameTools.step(0.3))
        self.assertFalse(GameTools.step(0.1))

    def test_weighted_sample_is_unique(self):
        result = GameTools.weighted_random_sample(["a", "b", "c"], [1, 1, 1], 2, 1)
        self.assertEqual(len(result), 2)
        self.assertEqual(len(set(result)), 2)


if __name__ == "__main__":
    unittest.main()
