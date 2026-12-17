import os
from datetime import datetime, timezone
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


def _error_message_for_status(
    status_code: int,
    tag: str,
    detail: str | None = None,
) -> str:
    if status_code == 400:
        return f"Formato de Player Tag inválido: {tag}."
    if status_code == 403:
        base = (
            "Acesso recusado pela API (403). Verifica se a `CLASH_ROYALE_API_KEY` "
            "está correta e se o teu IP atual está autorizado em developer.clashroyale.com."
        )
        return f"{base} ({detail})" if detail else base
    if status_code == 404:
        return f"Jogador `{tag}` não encontrado."
    if status_code == 429:
        return "Limite de pedidos à API atingido (429). Tenta novamente dentro de momentos."
    if status_code == 503:
        return "A API do Clash Royale está temporariamente em manutenção (503)."
    return f"Erro inesperado da API do Clash Royale (HTTP {status_code})."


def _request_player_endpoint(
    tag: str,
    suffix: str = "",
    api_key: str | None = None,
    timeout: float = 10.0,
) -> Any:
    """Executa um pedido GET autenticado a um endpoint de jogador da API oficial."""
    token = (api_key or os.getenv("CLASH_ROYALE_API_KEY") or "").strip()
    if not token:
        raise ClashRoyaleAPIError(
            "Falta configurar a variável `CLASH_ROYALE_API_KEY` no ficheiro `.env`."
        )

    normalized_tag = normalize_tag(tag)
    encoded_tag = quote(normalized_tag, safe="")
    url = f"{BASE_URL}/players/{encoded_tag}{suffix}"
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
        detail: str | None = None
        try:
            payload = response.json()
            if isinstance(payload, dict) and isinstance(payload.get("message"), str):
                detail = payload["message"]
        except ValueError:
            pass
        raise ClashRoyaleAPIError(
            _error_message_for_status(
                response.status_code, normalized_tag, detail=detail
            )
        )

    return response.json()


def fetch_player(
    tag: str,
    api_key: str | None = None,
    timeout: float = 10.0,
) -> dict[str, Any]:
    """Obtém os dados do jogador a partir da API oficial do Clash Royale."""
    data = _request_player_endpoint(tag, "", api_key=api_key, timeout=timeout)
    return data if isinstance(data, dict) else {}


def fetch_battle_log(
    tag: str,
    api_key: str | None = None,
    timeout: float = 10.0,
) -> list[dict[str, Any]]:
    """Obtém o histórico de partidas recentes do jogador a partir da API oficial."""
    data = _request_player_endpoint(tag, "/battlelog", api_key=api_key, timeout=timeout)
    return data if isinstance(data, list) else []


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


def parse_battle_time(battle_time: str | None) -> datetime | None:
    """Converte o campo `battleTime` da API para `datetime` UTC."""
    if not battle_time:
        return None
    for fmt in ("%Y%m%dT%H%M%S.%fZ", "%Y%m%dT%H%M%SZ"):
        try:
            return datetime.strptime(battle_time, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


def format_battle_time(battle_time: str | None) -> str:
    """Formata a data/hora de uma partida para leitura humana."""
    dt = parse_battle_time(battle_time)
    if dt is None:
        return battle_time or "Data desconhecida"
    return dt.strftime("%d/%m %H:%M UTC")


def _select_player_entry(
    team: list[dict[str, Any]],
    player_tag: str | None = None,
) -> dict[str, Any]:
    """Seleciona o registo do jogador dentro da lista `team`."""
    if not team:
        return {}
    if player_tag:
        try:
            target = normalize_tag(player_tag)
            for member in team:
                member_tag = member.get("tag")
                if member_tag and normalize_tag(str(member_tag)) == target:
                    return member
        except ValueError:
            pass
    return team[0]


def classify_battle_result(
    battle: dict[str, Any],
    player_tag: str | None = None,
) -> tuple[str, int, int]:
    """Devolve `(resultado, coroas_jogador, coroas_adversario)` de uma partida."""
    team = battle.get("team") or []
    opponent = battle.get("opponent") or []
    player_entry = _select_player_entry(team, player_tag)
    opp_entry = opponent[0] if opponent else {}

    team_crowns = int(player_entry.get("crowns") or 0)
    opp_crowns = int(opp_entry.get("crowns") or 0)
    if team_crowns > opp_crowns:
        return "Vitória", team_crowns, opp_crowns
    if team_crowns < opp_crowns:
        return "Derrota", team_crowns, opp_crowns
    return "Empate", team_crowns, opp_crowns


def summarize_battle_log(
    battles: list[dict[str, Any]],
    player_tag: str | None = None,
) -> dict[str, int]:
    """Calcula totais de vitórias, derrotas e empates no histórico carregado."""
    wins = 0
    losses = 0
    draws = 0
    for battle in battles:
        result, _, _ = classify_battle_result(battle, player_tag=player_tag)
        if result == "Vitória":
            wins += 1
        elif result == "Derrota":
            losses += 1
        else:
            draws += 1
    return {
        "total": len(battles),
        "wins": wins,
        "losses": losses,
        "draws": draws,
    }


def _format_deck_line(
    cards: list[dict[str, Any]],
    support_cards: list[dict[str, Any]] | None = None,
) -> str:
    """Formata um deck de partida de forma compacta com níveis, variantes e torre."""
    card_parts: list[str] = []
    for card in cards:
        name = card.get("name", "?")
        lvl = display_card_level(card)
        variant = card_variant_label(card)
        variant_str = f" {variant}" if variant else ""
        card_parts.append(f"{name} (Nv.{lvl}{variant_str})")

    meta_parts: list[str] = []
    avg = average_elixir(cards)
    if avg > 0:
        meta_parts.append(f"{avg:.1f} elixir")
    if support_cards:
        towers = ", ".join(
            f"{s.get('name', '?')} Nv.{display_card_level(s)}" for s in support_cards
        )
        meta_parts.append(f"Torre: {towers}")

    meta_str = f" [{', '.join(meta_parts)}]" if meta_parts else ""
    cards_str = ", ".join(card_parts) if card_parts else "Sem cartas registadas"
    return f"{cards_str}{meta_str}"


def format_battle_summary(
    battle: dict[str, Any],
    player_tag: str | None = None,
) -> str:
    """Formata uma partida individual para o contexto do LLM."""
    team = battle.get("team") or []
    opponent = battle.get("opponent") or []
    player_entry = _select_player_entry(team, player_tag)

    result, team_crowns, opp_crowns = classify_battle_result(
        battle, player_tag=player_tag
    )
    mode = (battle.get("gameMode") or {}).get("name") or battle.get("type") or "Partida"
    arena = (battle.get("arena") or {}).get("name")
    when = format_battle_time(battle.get("battleTime"))

    trophy_change = player_entry.get("trophyChange")
    trophy_str = ""
    if isinstance(trophy_change, int):
        sign = "+" if trophy_change > 0 else ""
        trophy_str = f" | Troféus: {sign}{trophy_change}"

    arena_str = f" | Arena: {arena}" if arena else ""
    header = f"- {result} ({team_crowns}-{opp_crowns}) | {mode}{arena_str}{trophy_str} | {when}"

    lines = [header]
    player_cards = player_entry.get("cards") or []
    player_support = player_entry.get("supportCards") or []
    lines.append(
        f"  Deck do jogador: {_format_deck_line(player_cards, player_support)}"
    )

    if opponent:
        for idx, opp in enumerate(opponent, start=1):
            opp_name = opp.get("name", "Adversário")
            opp_tag = opp.get("tag", "")
            opp_label = f"{opp_name} ({opp_tag})" if opp_tag else opp_name
            prefix = "Adversário" if len(opponent) == 1 else f"Adversário {idx}"
            opp_cards = opp.get("cards") or []
            opp_support = opp.get("supportCards") or []
            lines.append(
                f"  {prefix} ({opp_label}): {_format_deck_line(opp_cards, opp_support)}"
            )

    return "\n".join(lines)


def format_battle_log_context(
    battles: list[dict[str, Any]],
    player_tag: str | None = None,
    limit: int = 10,
) -> str:
    """Formata o histórico de partidas recentes para contexto do LLM."""
    if not battles:
        return "Sem histórico de partidas recentes disponível."

    stats = summarize_battle_log(battles, player_tag=player_tag)
    total = stats["total"]
    winrate = (stats["wins"] / total * 100) if total else 0.0
    summary_line = (
        f"Resumo recente ({total} partidas): "
        f"{stats['wins']} vitórias, {stats['losses']} derrotas, {stats['draws']} empates "
        f"({winrate:.0f}% winrate)."
    )

    recent_battles = battles[:limit]
    lines = [summary_line, f"Últimas {len(recent_battles)} partidas em detalhe:"]
    for battle in recent_battles:
        lines.append(format_battle_summary(battle, player_tag=player_tag))

    return "\n".join(lines)
