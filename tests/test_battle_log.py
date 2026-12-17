import unittest
from unittest.mock import MagicMock, patch

from royal_tactician.clash_api import (
    ClashRoyaleAPIError,
    classify_battle_result,
    fetch_battle_log,
    format_battle_log_context,
    format_battle_time,
    summarize_battle_log,
)
from royal_tactician.knowledge import retrieve_relevant_knowledge


def _sample_battles():
    return [
        {
            "type": "PvP",
            "battleTime": "20261217T153026.000Z",
            "gameMode": {"id": 72000006, "name": "Ladder"},
            "arena": {"id": 54000015, "name": "Summit of Heroes"},
            "team": [
                {
                    "tag": "#2QCGJ2C2P",
                    "name": "skehmet",
                    "crowns": 2,
                    "trophyChange": 30,
                    "cards": [
                        {
                            "name": "Knight",
                            "level": 15,
                            "maxLevel": 16,
                            "elixirCost": 3,
                            "evolutionLevel": 2,
                        },
                        {
                            "name": "Cannon",
                            "level": 15,
                            "maxLevel": 16,
                            "elixirCost": 3,
                            "evolutionLevel": 1,
                        },
                    ],
                    "supportCards": [
                        {"name": "Tower Princess", "level": 15, "maxLevel": 16}
                    ],
                }
            ],
            "opponent": [
                {
                    "tag": "#OPP123",
                    "name": "Rival",
                    "crowns": 1,
                    "cards": [
                        {"name": "Ronin", "level": 5, "maxLevel": 8, "elixirCost": 5},
                        {"name": "Hog Rider", "level": 13, "maxLevel": 14, "elixirCost": 4},
                    ],
                    "supportCards": [
                        {"name": "Royal Chef", "level": 6, "maxLevel": 8}
                    ],
                }
            ],
        },
        {
            "type": "pathOfLegend",
            "battleTime": "20261217T140000Z",
            "gameMode": {"id": 72000450, "name": "Path of Legends"},
            "team": [
                {
                    "tag": "#OTHER",
                    "name": "Teammate",
                    "crowns": 1,
                    "cards": [{"name": "Archers", "level": 14, "maxLevel": 16, "elixirCost": 3}],
                },
                {
                    "tag": "#2QCGJ2C2P",
                    "name": "skehmet",
                    "crowns": 1,
                    "cards": [{"name": "Fireball", "level": 14, "maxLevel": 14, "elixirCost": 4}],
                },
            ],
            "opponent": [
                {
                    "tag": "#OPP456",
                    "name": "Boss",
                    "crowns": 3,
                    "cards": [{"name": "P.E.K.K.A", "level": 10, "maxLevel": 11, "elixirCost": 7}],
                }
            ],
        },
        {
            "type": "friendly",
            "battleTime": "20261217T120000.000Z",
            "gameMode": {"name": "Friendly"},
            "team": [{"tag": "#2QCGJ2C2P", "name": "skehmet", "crowns": 1, "cards": []}],
            "opponent": [{"tag": "#OPP789", "name": "Friend", "crowns": 1, "cards": []}],
        },
    ]


class TestBattleLog(unittest.TestCase):
    def test_format_battle_time(self):
        self.assertEqual(format_battle_time("20261217T153026.000Z"), "17/12 15:30 UTC")
        self.assertEqual(format_battle_time("20261217T140000Z"), "17/12 14:00 UTC")
        self.assertEqual(format_battle_time("invalid"), "invalid")
        self.assertEqual(format_battle_time(None), "Data desconhecida")

    def test_classify_and_summarize_battle_log(self):
        battles = _sample_battles()
        self.assertEqual(
            classify_battle_result(battles[0], player_tag="#2QCGJ2C2P"),
            ("Vitória", 2, 1),
        )
        self.assertEqual(
            classify_battle_result(battles[1], player_tag="#2QCGJ2C2P"),
            ("Derrota", 1, 3),
        )
        self.assertEqual(
            classify_battle_result(battles[2], player_tag="#2QCGJ2C2P"),
            ("Empate", 1, 1),
        )

        summary = summarize_battle_log(battles, player_tag="#2QCGJ2C2P")
        self.assertEqual(summary, {"total": 3, "wins": 1, "losses": 1, "draws": 1})

    def test_format_battle_log_context_includes_decks_crowns_and_towers(self):
        battles = _sample_battles()
        ctx = format_battle_log_context(battles, player_tag="2qcgj2c2p", limit=2)

        self.assertIn("Resumo recente (3 partidas): 1 vitórias, 1 derrotas, 1 empates (33% winrate).", ctx)
        self.assertIn("Últimas 2 partidas em detalhe:", ctx)
        self.assertIn("Vitória (2-1) | Ladder | Arena: Summit of Heroes | Troféus: +30 | 17/12 15:30 UTC", ctx)
        self.assertIn("Knight (Nv.15 Herói)", ctx)
        self.assertIn("Cannon (Nv.15 Evo)", ctx)
        self.assertIn("Torre: Tower Princess Nv.15", ctx)
        self.assertIn("Adversário (Rival (#OPP123)): Ronin (Nv.13), Hog Rider (Nv.15) [4.5 elixir, Torre: Royal Chef Nv.14]", ctx)
        # Second battle selects the player's own entry by tag instead of teammate's
        self.assertIn("Fireball (Nv.16)", ctx)
        self.assertNotIn("Friendly", ctx)

    def test_format_battle_log_context_empty(self):
        self.assertEqual(
            format_battle_log_context([]),
            "Sem histórico de partidas recentes disponível.",
        )

    @patch("royal_tactician.clash_api.httpx.get")
    def test_fetch_battle_log_calls_official_endpoint(self, mock_get):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = _sample_battles()
        mock_get.return_value = mock_response

        result = fetch_battle_log(" 2qcgj2c2p ", api_key="secret-token")

        self.assertEqual(len(result), 3)
        mock_get.assert_called_once_with(
            "https://api.clashroyale.com/v1/players/%232QCGJ2C2P/battlelog",
            headers={"Authorization": "Bearer secret-token"},
            timeout=10.0,
        )

    @patch("royal_tactician.clash_api.httpx.get")
    def test_fetch_battle_log_raises_on_http_error(self, mock_get):
        mock_response = MagicMock()
        mock_response.status_code = 404
        mock_response.json.return_value = {}
        mock_get.return_value = mock_response

        with self.assertRaises(ClashRoyaleAPIError):
            fetch_battle_log("#2QCGJ2C2P", api_key="secret-token")

    @patch("royal_tactician.clash_api.httpx.get")
    def test_fetch_battle_log_403_includes_api_detail(self, mock_get):
        mock_response = MagicMock()
        mock_response.status_code = 403
        mock_response.json.return_value = {
            "reason": "accessDenied.invalidIp",
            "message": "Invalid authorization: API key does not allow access from IP 193.136.33.119",
        }
        mock_get.return_value = mock_response

        with self.assertRaises(ClashRoyaleAPIError) as ctx:
            fetch_battle_log("#2QCGJ2C2P", api_key="secret-token")
        self.assertIn("193.136.33.119", str(ctx.exception))

    def test_knowledge_retrieval_uses_recent_battle_cards(self):
        battles = _sample_battles()
        kb = retrieve_relevant_knowledge(
            "o que correu mal contra este adversário?",
            battle_log=battles,
        )
        self.assertIn("## Ronin", kb)
        self.assertIn("## Royal Chef", kb)


if __name__ == "__main__":
    unittest.main()
