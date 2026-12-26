import os

import httpx
import streamlit as st


API_URL = os.getenv(
    "HR_API_URL",
    "http://127.0.0.1:8000",
).rstrip("/")


st.set_page_config(
    page_title="HR Policy Assistant",
    page_icon="📚",
    layout="wide",
)


if "messages" not in st.session_state:

    st.session_state.messages = []


# Sidebar settings
with st.sidebar:

    st.header("⚙️ Settings")

    top_k = st.slider(
        "Retrieved chunks",
        min_value=1,
        max_value=10,
        value=3,
    )

    show_sources = st.checkbox(
        "Show citations",
        value=True,
    )

    if st.button("Clear Conversation"):

        st.session_state.messages = []

        st.rerun()

    st.divider()

    try:

        health_response = httpx.get(
            f"{API_URL}/health",
            timeout=5,
        )

        health_response.raise_for_status()

        health = health_response.json()

        if health["status"] == "healthy":

            st.success("Backend connected")

        else:

            st.warning("Backend not ready")

        st.metric(
            "Indexed chunks",
            health["indexed_chunks"],
        )

        st.caption(
            f"LLM: {health['model']}"
        )

    except httpx.HTTPError:

        st.error("Backend unavailable")


st.title("📚 HR Policy Assistant")

st.caption(
    "Ask questions and receive grounded HR policy "
    "answers with source citations."
)


def render_message(message):

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant":

            if show_sources and message.get("sources"):

                with st.expander("📄 Sources"):

                    for source in message["sources"]:

                        st.text(
                            f"[{source['source_id']}] "
                            f"{source['document']}"
                        )

                        st.caption(
                            f"Page: {source['page']} | "
                            f"Similarity: "
                            f"{source['similarity']:.4f}"
                        )

            st.caption(
                f"Retrieved chunks: "
                f"{message.get('retrieved_chunks', 0)} | "
                f"Response time: "
                f"{message.get('response_time', 0):.2f}s"
            )


# Display conversation
for message in st.session_state.messages:

    render_message(message)


question = st.chat_input(
    "Ask an HR policy question..."
)


if question and question.strip():

    user_message = {
        "role": "user",
        "content": question,
    }

    st.session_state.messages.append(
        user_message
    )

    render_message(user_message)

    try:

        with st.spinner(
            "Searching policies and verifying answer..."
        ):

            response = httpx.post(
                f"{API_URL}/chat",
                json={
                    "question": question,
                    "top_k": top_k,
                },
                timeout=90,
            )

            response.raise_for_status()

            result = response.json()

        assistant_message = {
            "role": "assistant",
            "content": result["answer"],
            "sources": result["sources"],
            "retrieved_chunks": result["retrieved_chunks"],
            "response_time": result["response_time"],
        }

        st.session_state.messages.append(
            assistant_message
        )

        render_message(assistant_message)

    except httpx.TimeoutException:

        st.error("The request timed out. Please try again.")

    except httpx.HTTPError:

        st.error(
            "Unable to communicate with the HR Policy API."
        )