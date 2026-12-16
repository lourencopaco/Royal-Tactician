import streamlit as st

st.set_page_config(
    page_title="Tactician",
    page_icon="♟️",
)

st.write("# Tactician")

st.write("## The place to discuss tactics")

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

    #testar o fluxo
    reply = (
        f"Recebi a tua mensagem: **{prompt}**\n\n"
        "*(No próximo passo vamos ligar a IA aqui para te responder como coach!)*"
    )
    with st.chat_message("assistant"):
        st.markdown(reply)
    st.session_state.messages.append({"role": "assistant", "content": reply})
