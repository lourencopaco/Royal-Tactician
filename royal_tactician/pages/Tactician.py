import os

import streamlit as st
from dotenv import load_dotenv
from llama_index.core.base.llms.types import ChatMessage, MessageRole
from llama_index.llms.google_genai import GoogleGenAI

# Carrega as variáveis do .env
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


@st.cache_resource
def get_llm() -> GoogleGenAI:
    return GoogleGenAI(model="gemini-3.8-flash")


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
        try:
            with st.spinner("A pensar na melhor jogada..."):
                llm = get_llm()
                history = build_chat_history(st.session_state.messages)
                response = llm.chat(history)
                reply = response.message.content or "Não consegui gerar uma resposta."
            st.markdown(reply)
            st.session_state.messages.append({"role": "assistant", "content": reply})
        except Exception as exc:
            st.error(f"Erro ao contactar a IA: {exc}")