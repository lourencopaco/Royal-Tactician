from collections.abc import Sequence
from mimetypes import guess_type
from typing import Any

from llama_index.core.base.llms.types import (
    ChatMessage,
    ImageBlock,
    MessageRole,
    TextBlock,
)

SUPPORTED_IMAGE_EXTENSIONS = ("png", "jpg", "jpeg", "webp")

DEFAULT_IMAGE_PROMPT = (
    "Analisa esta imagem no contexto de Clash Royale e dá conselhos táticos práticos."
)

SYSTEM_PROMPT = """És o Royal Tactician, um coach tático de Clash Royale.
Ajuda o jogador com construção de decks, trocas de elixir, posicionamento, análise de partidas recentes e estratégia.
Regras:
- Responde em português de forma clara, direta e prática.
- Confia sempre nas cartas, níveis (o máximo atual é 16) e mecânicas presentes nos dados do jogador, no histórico de partidas e na base de conhecimento fornecida; nunca afirmes que uma carta desses dados não existe.
- Quando o jogador enviar imagens ou capturas de ecrã (campo de batalha, deck, perfil ou fim de partida), analisa cuidadosamente as cartas visíveis, barras/custos de elixir, vida das torres, posicionamento das tropas, variantes Evo/Herói e Tower Troops, cruzando com os dados do jogador quando disponíveis.
- Se algo na imagem estiver cortado, desfocado ou ilegível, ou se não tiveres a certeza de um número exato (dano, vida, balanço mais recente), diz claramente em vez de inventar.
- Faz perguntas úteis quando precisares de saber as cartas, níveis ou arena do jogador."""


def infer_image_mimetype(
    filename: str | None,
    provided_type: str | None = None,
) -> str:
    """Determina o MIME type da imagem a partir do tipo reportado ou da extensão."""
    if provided_type and provided_type.startswith("image/"):
        return provided_type

    if filename:
        guessed, _ = guess_type(filename)
        if guessed and guessed.startswith("image/"):
            return guessed

    return "image/png"


def extract_uploaded_images(files: Sequence[Any] | None) -> list[dict[str, Any]]:
    """Extrai bytes, MIME type e nome de ficheiros carregados no chat_input."""
    images: list[dict[str, Any]] = []
    for file in files or ():
        data = file.getvalue() if hasattr(file, "getvalue") else file.read()
        if not data:
            continue
        name = getattr(file, "name", None) or "imagem.png"
        mime_type = infer_image_mimetype(name, getattr(file, "type", None))
        images.append(
            {
                "data": data,
                "mime_type": mime_type,
                "name": name,
            }
        )
    return images


def build_chat_history(
    messages: list[dict[str, Any]],
    player_context: str | None = None,
    knowledge_context: str | None = None,
    battle_log_context: str | None = None,
) -> list[ChatMessage]:
    """Constrói o histórico de mensagens (incluindo blocos de imagem) para o LLM."""
    parts = [SYSTEM_PROMPT]
    if player_context:
        parts.append(
            "Dados atuais do jogador (usa esta informação para personalizar os teus conselhos):\n"
            f"{player_context}"
        )
    if battle_log_context:
        parts.append(
            "Histórico recente de partidas do jogador (usa esta informação para analisar matchups, tendências e últimas partidas):\n"
            f"{battle_log_context}"
        )
    if knowledge_context:
        parts.append(
            "Base de conhecimento atualizada de Clash Royale (cartas recentes, mecânicas e níveis atuais):\n"
            f"{knowledge_context}"
        )
    system_prompt = "\n\n".join(parts)
    history = [ChatMessage(role=MessageRole.SYSTEM, content=system_prompt)]

    for msg in messages:
        # A API do Gemini espera que o histórico comece com uma mensagem do utilizador,
        # por isso ignoramos a saudação inicial fixa do assistente.
        if msg["role"] == "assistant" and len(history) == 1:
            continue

        role = MessageRole.USER if msg["role"] == "user" else MessageRole.ASSISTANT
        text = (msg.get("content") or "").strip()
        images = msg.get("images") or []

        if images and role == MessageRole.USER:
            blocks: list[TextBlock | ImageBlock] = [
                TextBlock(text=text or DEFAULT_IMAGE_PROMPT)
            ]
            for img in images:
                blocks.append(
                    ImageBlock(
                        image=img["data"],
                        image_mimetype=img.get("mime_type") or "image/png",
                    )
                )
            history.append(ChatMessage(role=role, blocks=blocks))
        else:
            history.append(ChatMessage(role=role, content=msg.get("content", "")))

    return history
