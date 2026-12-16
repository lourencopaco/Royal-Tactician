import unittest

from royal_tactician.card_stats import format_card_stats_summary, scale_stat
from royal_tactician.clash_api import card_variant_label, format_player_context
from royal_tactician.knowledge import retrieve_relevant_knowledge


class TestCardStats(unittest.TestCase):
    def test_scale_stat_level_11_is_identity(self):
        self.assertEqual(scale_stat(1779, 11), 1779)

    def test_scale_stat_scales_up_with_level(self):
        # Ronin Lv. 11 HP 1779 -> Lv. 13: round(1779 * (3.09 / 2.56)) = 2147
        self.assertEqual(scale_stat(1779, 13), 2147)
        # Hog Rider Lv. 11 HP 1697 -> Lv. 16: round(1697 * (4.10 / 2.56)) = 2718
        self.assertEqual(scale_stat(1697, 16), 2718)

    def test_format_card_stats_summary(self):
        ronin_summary = format_card_stats_summary("Ronin", 13)
        self.assertIsNotNone(ronin_summary)
        self.assertIn("HP ~2147", ronin_summary)
        self.assertIn("Hit 1.3s", ronin_summary)
        self.assertIsNone(format_card_stats_summary("Unknown Card", 11))

    def test_format_player_context_includes_scaled_stats(self):
        sample_player = {
            "name": "skehmet",
            "tag": "#2QCGJ2C2P",
            "expLevel": 59,
            "trophies": 11731,
            "bestTrophies": 11731,
            "arena": {"name": "Summit of Heroes"},
            "wins": 1000,
            "losses": 800,
            "currentDeck": [
                {
                    "name": "Ronin",
                    "level": 5,
                    "maxLevel": 8,
                    "elixirCost": 5,
                },
                {
                    "name": "Fireball",
                    "level": 14,
                    "maxLevel": 14,
                    "elixirCost": 4,
                },
            ],
            "cards": [],
        }
        ctx = format_player_context(sample_player)
        self.assertIn("Ronin (Nível 13, 5 elixir) | HP ~2147", ctx)
        self.assertIn("Fireball (Nível 16, 4 elixir) | Dano ~1102, Dano Torre ~255", ctx)

    def test_card_variant_label_and_hero_context(self):
        self.assertEqual(card_variant_label({"evolutionLevel": 1}), "Evo")
        self.assertEqual(card_variant_label({"evolutionLevel": 2}), "Herói")
        self.assertEqual(card_variant_label({"evolutionLevel": 3}), "Evo + Herói")
        self.assertEqual(card_variant_label({}), "")

        player = {
            "name": "skehmet",
            "tag": "#2QCGJ2C2P",
            "currentDeck": [
                {"name": "Knight", "level": 15, "maxLevel": 16, "elixirCost": 3, "evolutionLevel": 2},
                {"name": "Cannon", "level": 15, "maxLevel": 16, "elixirCost": 3, "evolutionLevel": 1},
            ],
            "cards": [],
        }
        ctx = format_player_context(player)
        self.assertIn("Knight (Nível 15, 3 elixir) (Herói)", ctx)
        self.assertIn("Cannon (Nível 15, 3 elixir) (Evo)", ctx)

        kb = retrieve_relevant_knowledge("como usar o knight?", player_data=player)
        self.assertIn("## Hero Knight", kb)


if __name__ == "__main__":
    unittest.main()
