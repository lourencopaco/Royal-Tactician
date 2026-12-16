import os
from typing import Any
from urllib.parse import quote

import httpx

try:
    from royal_tactician.card_stats import format_card_stats_summary
except ImportError:
    from card_stats import format_card_stats_summary

BASE_URL = "https://api.clashroyale.com/v1"


class ClashRoyaleAPIError(Exception):
    """Erro ao comunicar com a API oficial do Clash Royale."""


def normalize_tag(tag: str) -> str:
    """Normaliza uma player tag (ex.: ' 2pp ' -> '#2PP')."""
    cleaned = tag.strip().upper()
    if not cleaned:
        raise ValueError("A Player Tag não pode estar vazia.")
    if not cleaned.startswith("#"):
        cleaned = f"#{cleaned}"
    if len(cleaned) < 4:
        raise ValueError("A Player Tag parece demasiado curta (ex.: #2PP).")
    return cleaned


def display_card_level(card: dict[str, Any]) -> int:
    """Converte o nível relativo da API para o nível real de jogo (1-16)."""
    level = int(card.get("level", 1))
    max_level = int(card.get("maxLevel", 16))
    return 16 - max_level + level


def card_variant_label(card: dict[str, Any]) -> str:
    """Identifica se a carta está em versão Evo (1), Herói (2) ou ambas (3)."""
    evo_level = card.get("evolutionLevel")
    if evo_level == 1:
        return "Evo"
    if evo_level == 2:
        return "Herói"
    if evo_level == 3:
        return "Evo + Herói"
    return ""


def average_elixir(deck: list[dict[str, Any]]) -> float:
    """Calcula o custo médio de elixir de um deck."""
    costs = [float(card["elixirCost"]) for card in deck if "elixirCost" in card]
    if not costs:
        return 0.0
    return sum(costs) / len(costs)


def _error_message_for_status(status_code: int, tag: str) -> str:
    if status_code == 400:
        return f"Formato de Player Tag inválido: {tag}."
    if status_code == 403:
        return (
            "Acesso recusado pela API (403). Verifica se a `CLASH_ROYALE_API_KEY` "
            "está correta e se o teu IP atual está autorizado em developer.clashroyale.com."
        )
    if status_code == 404:
        return f"Jogador `{tag}` não encontrado."
    if status_code == 429:
        return "Limite de pedidos à API atingido (429). Tenta novamente dentro de momentos."
    if status_code == 503:
        return "A API do Clash Royale está temporariamente em manutenção (503)."
    return f"Erro inesperado da API do Clash Royale (HTTP {status_code})."


def fetch_player(
    tag: str,
    api_key: str | None = None,
    timeout: float = 10.0,
) -> dict[str, Any]:
    """Obtém os dados do jogador a partir da API oficial do Clash Royale."""
    token = (api_key or os.getenv("CLASH_ROYALE_API_KEY") or "").strip()
    if not token:
        raise ClashRoyaleAPIError(
            "Falta configurar a variável `CLASH_ROYALE_API_KEY` no ficheiro `.env`."
        )

    normalized_tag = normalize_tag(tag)
    encoded_tag = quote(normalized_tag, safe="")
    url = f"{BASE_URL}/players/{encoded_tag}"
    headers = {"Authorization": f"Bearer {token}"}

    try:
        response = httpx.get(url, headers=headers, timeout=timeout)
    except httpx.TimeoutException as exc:
        raise ClashRoyaleAPIError(
            "Tempo limite esgotado ao contactar a API do Clash Royale."
        ) from exc
    except httpx.HTTPError as exc:
        raise ClashRoyaleAPIError(
            f"Erro de ligação à API do Clash Royale: {exc}"
        ) from exc

    if response.status_code != 200:
        raise ClashRoyaleAPIError(
            _error_message_for_status(response.status_code, normalized_tag)
        )

    return response.json()


def format_player_context(player: dict[str, Any]) -> str:
    """Formata os dados principais do jogador para contexto do LLM."""
    name = player.get("name", "Desconhecido")
    tag = player.get("tag", "")
    exp_level = player.get("expLevel", "?")
    trophies = player.get("trophies", 0)
    best_trophies = player.get("bestTrophies", 0)
    arena = (player.get("arena") or {}).get("name", "Desconhecida")
    clan = (player.get("clan") or {}).get("name")
    wins = player.get("wins", 0)
    losses = player.get("losses", 0)

    deck = player.get("currentDeck") or []
    avg_elixir = average_elixir(deck)
    deck_lines = []
    for card in deck:
        card_name = card.get("name", "?")
        lvl = display_card_level(card)
        elixir = card.get("elixirCost", "?")
        variant = card_variant_label(card)
        variant_suffix = f" ({variant})" if variant else ""
        stats_summary = format_card_stats_summary(card_name, lvl)
        stats_suffix = f" | {stats_summary}" if stats_summary else ""
        deck_lines.append(
            f"- {card_name} (Nível {lvl}, {elixir} elixir){variant_suffix}{stats_suffix}"
        )

    cards = player.get("cards") or []
    top_cards = sorted(cards, key=display_card_level, reverse=True)[:16]
    top_cards_str = ", ".join(
        f"{c.get('name', '?')} (Nv.{display_card_level(c)})" for c in top_cards
    )

    lines = [
        f"Jogador: {name} ({tag})",
        f"Nível do Rei: {exp_level} | Troféus: {trophies} (Máximo: {best_trophies})",
        f"Arena: {arena} | Vitórias/Derrotas: {wins}/{losses}",
    ]
    if clan:
        lines.append(f"Clã: {clan}")
    if deck_lines:
        lines.append(f"Deck atual (Elixir médio: {avg_elixir:.1f}):")
        lines.extend(deck_lines)
    if top_cards_str:
        lines.append(f"Cartas mais evoluídas disponíveis: {top_cards_str}")

    return "\n".join(lines)
