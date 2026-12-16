import os

import streamlit as st
from dotenv import load_dotenv
from llama_index.core.base.llms.types import ChatMessage, MessageRole
from llama_index.llms.google_genai import GoogleGenAI
from google.genai import types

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
Ajuda o jogador com construção de decks, trocas de elixir, posicionamento e estratégia.
Regras:
- Responde em português de forma clara, direta e prática.
- Se não tiveres a certeza de um número exato (dano, vida, balanço mais recente), diz claramente em vez de inventar.
- Faz perguntas úteis quando precisares de saber as cartas, níveis ou arena do jogador."""


MODELS = ["gemini-3.5-flash-lite", "gemini-3.8-flash"]


@st.cache_resource
def get_llm(model_name: str) -> GoogleGenAI:
    config = types.GenerateContentConfig(
        temperature=0.3,
        thinking_config=types.ThinkingConfig(
            thinking_level=types.ThinkingLevel.LOW,
            include_thoughts=False,
        ),
    )
    http_options = types.HttpOptions(
        timeout=15_000,  # 15 segundos em ms (evita ficar preso à espera)
        retry_options=types.HttpRetryOptions(attempts=1),
    )
    return GoogleGenAI(
        model=model_name,
        generation_config=config,
        http_options=http_options,
        max_retries=0,
    )


def build_chat_history(messages: list[dict[str, str]]) -> list[ChatMessage]:
    history = [ChatMessage(role=MessageRole.SYSTEM, content=SYSTEM_PROMPT)]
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

        for model_name in MODELS:
            try:
                llm = get_llm(model_name)
                history = build_chat_history(st.session_state.messages)
                reply = str(st.write_stream(stream_reply(llm, history)) or "")
                last_error = None
                break
            except Exception as exc:
                last_error = exc

        if last_error is not None:
            st.error(f"Erro ao contactar a IA: {last_error}")
        else:
            if not reply:
                reply = "Não consegui gerar uma resposta."
                st.markdown(reply)
            st.session_state.messages.append({"role": "assistant", "content": reply})
