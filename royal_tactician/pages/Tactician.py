import os

import streamlit as st
from dotenv import load_dotenv
from llama_index.core.base.llms.types import ChatMessage, MessageRole
from llama_index.llms.google_genai import GoogleGenAI
from google.genai import types

try:
    from royal_tactician.clash_api import (
        ClashRoyaleAPIError,
        average_elixir,
        card_variant_label,
        classify_battle_result,
        display_card_level,
        fetch_battle_log,
        fetch_player,
        format_battle_log_context,
        format_battle_time,
        format_player_context,
        summarize_battle_log,
    )
    from royal_tactician.knowledge import retrieve_relevant_knowledge
except ImportError:
    from clash_api import (
        ClashRoyaleAPIError,
        average_elixir,
        card_variant_label,
        classify_battle_result,
        display_card_level,
        fetch_battle_log,
        fetch_player,
        format_battle_log_context,
        format_battle_time,
        format_player_context,
        summarize_battle_log,
    )
    from knowledge import retrieve_relevant_knowledge

#Carrega as variáveis do .env
load_dotenv()

st.set_page_config(
    page_title="Tactician",
    page_icon="♟️",
)

st.write("# Tactician")
st.write("## The place to discuss tactics")

if not os.getenv("GOOGLE_API_KEY"):
    st.error("Falta configurar a variável `GOOGLE_API_KEY` no ficheiro `.env`.")
    st.stop()

SYSTEM_PROMPT = """És o Royal Tactician, um coach tático de Clash Royale.
Ajuda o jogador com construção de decks, trocas de elixir, posicionamento, análise de partidas recentes e estratégia.
Regras:
- Responde em português de forma clara, direta e prática.
- Confia sempre nas cartas, níveis (o máximo atual é 16) e mecânicas presentes nos dados do jogador, no histórico de partidas e na base de conhecimento fornecida; nunca afirmes que uma carta desses dados não existe.
- Se não tiveres a certeza de um número exato (dano, vida, balanço mais recente), diz claramente em vez de inventar.
- Faz perguntas úteis quando precisares de saber as cartas, níveis ou arena do jogador."""


MODELS = [
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.8-flash",
]


@st.cache_resource
def get_llm(model_name: str, timeout_ms: int = 60_000) -> GoogleGenAI:
    config = types.GenerateContentConfig(
        temperature=0.3,
        thinking_config=types.ThinkingConfig(
            thinking_level=types.ThinkingLevel.LOW,
            include_thoughts=False,
        ),
    )
    http_options = types.HttpOptions(
        timeout=timeout_ms,
        retry_options=types.HttpRetryOptions(attempts=1),
    )
    return GoogleGenAI(
        model=model_name,
        generation_config=config,
        http_options=http_options,
        max_retries=0,
    )


def build_chat_history(
    messages: list[dict[str, str]],
    player_context: str | None = None,
    knowledge_context: str | None = None,
    battle_log_context: str | None = None,
) -> list[ChatMessage]:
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
        history.append(ChatMessage(role=role, content=msg["content"]))
    return history

def stream_reply(llm: GoogleGenAI, history: list[ChatMessage]):
    seen_len = 0
    for chunk in llm.stream_chat(history):
        text = chunk.message.content or ""
        if len(text) > seen_len:
            yield text[seen_len:]
            seen_len = len(text)

def _load_player_profile(tag: str) -> str | None:
    """Carrega perfil e histórico de partidas para o session_state."""
    player = fetch_player(tag)
    resolved_tag = player.get("tag", tag)
    st.session_state.player_data = player
    st.session_state.player_tag = resolved_tag
    st.session_state.player_context = format_player_context(player)

    try:
        battles = fetch_battle_log(resolved_tag)
    except ClashRoyaleAPIError as exc:
        st.session_state.pop("battle_log", None)
        st.session_state.pop("battle_log_context", None)
        return str(exc)

    st.session_state.battle_log = battles
    st.session_state.battle_log_context = format_battle_log_context(
        battles, player_tag=resolved_tag
    )
    return None


def render_player_sidebar() -> None:
    with st.sidebar:
        st.header("Perfil do Jogador")

        if not os.getenv("CLASH_ROYALE_API_KEY"):
            st.warning(
                "Configura `CLASH_ROYALE_API_KEY` no `.env` para ligar à API do Clash Royale."
            )

        with st.form("player_tag_form"):
            tag_input = st.text_input(
                "Player Tag",
                value=st.session_state.get("player_tag", ""),
                placeholder="#2PP",
            )
            submitted = st.form_submit_button("Carregar perfil", use_container_width=True)

        if submitted:
            try:
                with st.spinner("A carregar perfil e histórico..."):
                    battle_warning = _load_player_profile(tag_input)
                player_name = st.session_state.player_data.get("name", "jogador")
                st.success(f"Perfil de {player_name} carregado!")
                if battle_warning:
                    st.warning(
                        f"Não foi possível carregar o histórico de partidas: {battle_warning}"
                    )
            except (ClashRoyaleAPIError, ValueError) as exc:
                st.error(str(exc))

        if player := st.session_state.get("player_data"):
            st.divider()
            st.subheader(f"{player.get('name', 'Jogador')} ({player.get('tag', '')})")

            col1, col2 = st.columns(2)
            col1.metric("Troféus", player.get("trophies", 0))
            col2.metric("Nível do Rei", player.get("expLevel", "?"))

            arena_name = (player.get("arena") or {}).get("name", "Desconhecida")
            st.caption(f"Arena: {arena_name}")

            deck = player.get("currentDeck") or []
            if deck:
                avg = average_elixir(deck)
                st.markdown(f"**Deck atual** ({avg:.1f} elixir médio)")
                for card in deck:
                    lvl = display_card_level(card)
                    variant = card_variant_label(card)
                    variant_suffix = f" ({variant})" if variant else ""
                    st.caption(f"• {card.get('name', '?')} — Nv. {lvl}{variant_suffix}")

            if "battle_log" in st.session_state:
                battles = st.session_state.get("battle_log") or []
                st.divider()
                st.markdown("**Histórico recente**")
                if battles:
                    stats = summarize_battle_log(battles, player_tag=player.get("tag"))
                    winrate = (stats["wins"] / stats["total"] * 100) if stats["total"] else 0.0
                    c1, c2 = st.columns(2)
                    c1.metric("Vitórias", stats["wins"])
                    c2.metric("Derrotas", stats["losses"])
                    draws_note = f" · {stats['draws']} empates" if stats["draws"] else ""
                    st.caption(f"{stats['total']} partidas · {winrate:.0f}% winrate{draws_note}")

                    with st.expander(f"Últimas {min(len(battles), 10)} partidas"):
                        for battle in battles[:10]:
                            result, team_crowns, opp_crowns = classify_battle_result(
                                battle, player_tag=player.get("tag")
                            )
                            icon = "✅" if result == "Vitória" else "❌" if result == "Derrota" else "⚖️"
                            mode = (battle.get("gameMode") or {}).get("name") or battle.get("type") or "Partida"
                            opponent = battle.get("opponent") or []
                            opp_name = (
                                ", ".join(o.get("name", "Adversário") for o in opponent)
                                if opponent
                                else "Adversário"
                            )
                            when = format_battle_time(battle.get("battleTime"))
                            st.caption(
                                f"{icon} **{result} {team_crowns}-{opp_crowns}** · {mode} vs {opp_name} ({when})"
                            )
                else:
                    st.caption("Sem partidas recentes registadas.")

            if st.button("Atualizar perfil e histórico", use_container_width=True):
                try:
                    with st.spinner("A atualizar perfil e histórico..."):
                        battle_warning = _load_player_profile(
                            st.session_state.get("player_tag", "")
                        )
                    if battle_warning:
                        st.warning(
                            f"Perfil atualizado, mas falhou o histórico: {battle_warning}"
                        )
                    else:
                        st.rerun()
                except (ClashRoyaleAPIError, ValueError) as exc:
                    st.error(str(exc))

            if st.button("Limpar perfil", use_container_width=True):
                st.session_state.pop("player_data", None)
                st.session_state.pop("player_context", None)
                st.session_state.pop("battle_log", None)
                st.session_state.pop("battle_log_context", None)
                st.rerun()


render_player_sidebar()

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Olá! Sou o Royal Tactician. Em que posso ajudar hoje?",
        }
    ]

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Escreve a tua dúvida sobre Clash Royale..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        reply = ""
        last_error: Exception | None = None
        placeholder = st.empty()
        knowledge_context = retrieve_relevant_knowledge(
            prompt,
            player_data=st.session_state.get("player_data"),
            battle_log=st.session_state.get("battle_log"),
        )
        history = build_chat_history(
            st.session_state.messages,
            player_context=st.session_state.get("player_context"),
            knowledge_context=knowledge_context,
            battle_log_context=st.session_state.get("battle_log_context"),
        )

        for model_name in MODELS:
            try:
                llm = get_llm(model_name, timeout_ms=60_000)
                with placeholder.container():
                    reply = str(st.write_stream(stream_reply(llm, history)) or "")
                last_error = None
                break
            except Exception as exc:
                last_error = exc
                placeholder.empty()

        if last_error is not None:
            st.error(f"Erro ao contactar a IA: {last_error}")
        else:
            if not reply:
                reply = "Não consegui gerar uma resposta."
                st.markdown(reply)
            st.session_state.messages.append({"role": "assistant", "content": reply})
