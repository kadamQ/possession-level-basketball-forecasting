import unittest

from model.teams import Teams


class TeamsTests(unittest.TestCase):
    def test_lookup(self):
        self.assertEqual(Teams.from_full_name("Boston Celtics").short_name, "BOS")
        self.assertEqual(Teams.from_short_name("CHI").city_name, "Chicago")


if __name__ == "__main__":
    unittest.main()
