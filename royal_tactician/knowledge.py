import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from llama_index.core import SimpleDirectoryReader
from llama_index.core.node_parser import MarkdownNodeParser

DEFAULT_KNOWLEDGE_DIR = Path(__file__).resolve().parents[1] / "data" / "knowledge"


def _tokenize(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) >= 3}


def _extract_title(content: str) -> str:
    for line in content.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            return stripped.lstrip("#").strip()
    return content.splitlines()[0].strip() if content.splitlines() else ""


@lru_cache(maxsize=4)
def load_knowledge_sections(
    knowledge_dir: Path = DEFAULT_KNOWLEDGE_DIR,
) -> tuple[dict[str, Any], ...]:
    """Carrega e indexa os ficheiros Markdown da base de conhecimento via LlamaIndex."""
    if not knowledge_dir.exists():
        return ()

    documents = SimpleDirectoryReader(
        input_dir=str(knowledge_dir),
        required_exts=[".md"],
    ).load_data()
    if not documents:
        return ()

    nodes = MarkdownNodeParser().get_nodes_from_documents(documents)
    sections: list[dict[str, Any]] = []
    for node in nodes:
        text = node.get_content().strip()
        if not text:
            continue
        title = _extract_title(text)
        sections.append(
            {
                "title": title,
                "title_lower": title.lower(),
                "text": text,
                "tokens": _tokenize(text),
            }
        )
    return tuple(sections)


def _extract_card_keywords(
    cards: list[dict[str, Any]],
    support_cards: list[dict[str, Any]] | None = None,
) -> tuple[list[str], bool]:
    """Extrai nomes de cartas (incluindo variante Hero) e se existe alguma evolução."""
    names: list[str] = []
    has_evo = False
    for card in cards:
        if name := card.get("name"):
            lowered = name.lower()
            names.append(lowered)
            if card.get("evolutionLevel") in (2, 3):
                names.append(f"hero {lowered}")
        if card.get("evolutionLevel"):
            has_evo = True
    for support in support_cards or []:
        if name := support.get("name"):
            names.append(name.lower())
    return names, has_evo


def retrieve_relevant_knowledge(
    query: str,
    player_data: dict[str, Any] | None = None,
    knowledge_dir: Path = DEFAULT_KNOWLEDGE_DIR,
    top_k: int = 6,
    battle_log: list[dict[str, Any]] | None = None,
) -> str:
    """Seleciona secções relevantes para o deck do jogador, histórico recente e pergunta."""
    sections = load_knowledge_sections(knowledge_dir)
    if not sections:
        return ""

    query_lower = query.lower()
    query_tokens = _tokenize(query)

    deck_names: list[str] = []
    has_evo = False
    if player_data:
        deck_names, has_evo = _extract_card_keywords(
            player_data.get("currentDeck") or [],
            player_data.get("currentSupportCards") or [],
        )

    recent_battle_names: list[str] = []
    if battle_log:
        seen_names: set[str] = set()
        for battle in battle_log[:2]:
            for side in ("team", "opponent"):
                for participant in battle.get(side) or []:
                    side_names, side_evo = _extract_card_keywords(
                        participant.get("cards") or [],
                        participant.get("supportCards") or [],
                    )
                    if side_evo:
                        has_evo = True
                    for card_name in side_names:
                        if card_name not in seen_names:
                            seen_names.add(card_name)
                            recent_battle_names.append(card_name)

    scored: list[tuple[int, int, str]] = []
    for idx, section in enumerate(sections):
        title_lower = section["title_lower"]
        score = 0

        for card_name in deck_names:
            if card_name and card_name in title_lower:
                score += 100

        for card_name in recent_battle_names:
            if card_name and card_name in title_lower:
                score += 45

        if has_evo and "evolution" in title_lower:
            score += 40

        if title_lower and title_lower in query_lower:
            score += 80

        overlap = len(query_tokens & section["tokens"])
        score += overlap * 5

        if score > 0:
            scored.append((score, -idx, section["text"]))

    scored.sort(reverse=True)
    return "\n\n".join(text for _, _, text in scored[:top_k])
