# ui/streamlit_app.py

import streamlit as st
import requests


API_URL = "http://127.0.0.1:8000"


# =========================
# UI CONFIG
# =========================
st.set_page_config(
    page_title="RAG Chatbot",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Document RAG System")


# =========================
# MODE SELECTION (🔥 NEW)
# =========================
mode = st.sidebar.radio(
    "Select Mode",
    ["Chat (Conversational)", "Query (Single Turn)"]
)


# =========================
# SESSION STATE
# =========================
if "messages" not in st.session_state:
    st.session_state.messages = []


# =========================
# SIDEBAR CONTROLS
# =========================
st.sidebar.header("Controls")

if st.sidebar.button("Clear Chat"):
    requests.post(f"{API_URL}/clear-chat", json={"clear": True})
    st.session_state.messages = []
    st.success("Chat cleared!")


# =========================
# DISPLAY HISTORY (ONLY FOR CHAT)
# =========================
if mode == "Chat (Conversational)":
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            if msg.get("guardrail", {}).get("blocked"):
                st.warning(f"Guardrail: {msg['guardrail'].get('reason', 'Response was filtered for safety.')}")
            if "sources" in msg:
                st.caption("Sources:")
                for src in msg["sources"]:
                    st.write(f"- {src}")


# =========================
# USER INPUT
# =========================
user_input = st.chat_input("Ask something...")

if user_input:

    # =========================
    # CHAT MODE
    # =========================
    if mode == "Chat (Conversational)":

        # Show user message
        st.chat_message("user").write(user_input)

        st.session_state.messages.append({
            "role": "user",
            "content": user_input
        })

        with st.spinner("Thinking..."):
            response = requests.post(
                f"{API_URL}/chat",
                json={"question": user_input}
            )
            data = response.json()

        answer = data.get("answer", "No answer")
        sources = data.get("sources", [])
        guardrail = data.get("guardrail", {})

        with st.chat_message("assistant"):
            st.write(answer)
            if guardrail.get("blocked"):
                st.warning(f"Guardrail: {guardrail.get('reason', 'Response was filtered for safety.')}")
            if sources:
                st.caption("Sources:")
                for src in sources:
                    st.write(f"- {src}")

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "sources": sources,
            "guardrail": guardrail
        })

    # =========================
    # QUERY MODE (🔥 NEW)
    # =========================
    else:

        with st.spinner("Processing..."):
            response = requests.post(
                f"{API_URL}/query",
                json={"question": user_input}
            )
            data = response.json()

        answer = data.get("answer", "No answer")
        sources = data.get("sources", [])
        guardrail = data.get("guardrail", {})

        # Display clean output (no chat history)
        st.subheader("Answer")
        st.write(answer)

        if guardrail.get("blocked"):
            st.warning(f"Guardrail: {guardrail.get('reason', 'Response was filtered for safety.')}")

        if sources:
            st.subheader("Sources")
            for src in sources:
                st.write(f"- {src}")