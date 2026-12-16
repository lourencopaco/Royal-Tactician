import json
from functools import lru_cache
from pathlib import Path
from typing import Any

DEFAULT_STATS_PATH = Path(__file__).resolve().parents[1] / "data" / "card_stats.json"

# Multiplicadores oficiais aproximados face ao Nível 1 (Power Level Multipliers)
LEVEL_MULTIPLIERS: dict[int, float] = {
    1: 1.00,
    2: 1.10,
    3: 1.21,
    4: 1.33,
    5: 1.46,
    6: 1.60,
    7: 1.76,
    8: 1.93,
    9: 2.12,
    10: 2.33,
    11: 2.56,
    12: 2.81,
    13: 3.09,
    14: 3.39,
    15: 3.73,
    16: 4.10,
}


def scale_stat(stat_lvl11: int | float, level: int) -> int:
    """Escala um stat base de Nível 11 para o nível real da carta."""
    if level == 11:
        return round(stat_lvl11)

    base_mult = LEVEL_MULTIPLIERS[11]
    target_mult = LEVEL_MULTIPLIERS.get(level)
    if target_mult is None:
        return round(stat_lvl11 * (1.1 ** (level - 11)))

    return round(stat_lvl11 * (target_mult / base_mult))


@lru_cache(maxsize=4)
def load_card_stats(stats_path: Path = DEFAULT_STATS_PATH) -> dict[str, dict[str, Any]]:
    """Carrega os stats base (Nível 11) a partir do ficheiro JSON."""
    if not stats_path.exists():
        return {}
    raw = json.loads(stats_path.read_text(encoding="utf-8"))
    cards = raw.get("cards") or {}
    return {name.lower(): data for name, data in cards.items()}


def format_card_stats_summary(
    card_name: str,
    level: int,
    stats_path: Path = DEFAULT_STATS_PATH,
) -> str | None:
    """Devolve um resumo com HP/Dano já escalados para o nível da carta."""
    stats_map = load_card_stats(stats_path)
    entry = stats_map.get(card_name.strip().lower())
    if not entry:
        return None

    parts: list[str] = []
    if "hp_11" in entry:
        parts.append(f"HP ~{scale_stat(entry['hp_11'], level)}")
    if "damage_11" in entry:
        parts.append(f"Dano ~{scale_stat(entry['damage_11'], level)}")
    if "crown_damage_11" in entry:
        parts.append(f"Dano Torre ~{scale_stat(entry['crown_damage_11'], level)}")
    if "hit_speed" in entry:
        parts.append(f"Hit {entry['hit_speed']}s")

    return ", ".join(parts) if parts else None
