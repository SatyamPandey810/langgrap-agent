
import streamlit as st
from src.chatbot import app as chatbot

st.set_page_config(
    page_title="College AI Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
.main {
    background-color: #f8fafc;
}
.block-container {
    max-width: 950px;
    padding-top: 2rem;
}
[data-testid="stSidebar"] {
    background-color: #111827;
}
[data-testid="stSidebar"] * {
    color: white;
}
.chat-user {
    background: #dbeafe;
    padding: 14px;
    border-radius: 12px;
    margin: 10px 0;
    color: #1e293b;
}
.chat-assistant {
    background: white;
    border: 1px solid #e2e8f0;
    padding: 14px;
    border-radius: 12px;
    margin: 10px 0;
    color: #1e293b;
}
.header {
    text-align: center;
    padding: 15px;
}
</style>
""", unsafe_allow_html=True)


# Session state
if "messages" not in st.session_state:
    st.session_state.messages = []

if "programme" not in st.session_state:
    st.session_state.programme = "BCA"


# Sidebar
with st.sidebar:
    st.title("🎓 College AI")
    st.caption("Your smart academic assistant")

    st.divider()

    st.subheader("Student Profile")

    programme = st.selectbox(
        "Select Programme",
        ["BCA", "BBA", "B.Com"],
        index=["BCA", "BBA", "B.Com"].index(
            st.session_state.programme
        )
    )

    st.session_state.programme = programme

    st.divider()

    if st.button("➕ New Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.subheader("Suggested Questions")

    suggestions = [
        "What is the attendance requirement?",
        "Explain the examination rules.",
        "What is the semester fee?",
        "What is the refund policy?"
    ]

    for question in suggestions:
        if st.button(question, use_container_width=True):
            st.session_state.pending_question = question
            st.rerun()

    st.divider()
    st.caption("Powered by LangGraph + Ollama + RAG")


# Main Header
st.markdown("""
<div class="header">
    <h1>🎓 College AI Assistant</h1>
    <p>Ask anything about academics, fees and college rules.</p>
</div>
""", unsafe_allow_html=True)

st.divider()

# Welcome message
if not st.session_state.messages:
    st.markdown("### 👋 Hello, Student!")
    st.write(
        f"Welcome! You are currently registered as a "
        f"**{programme}** student."
    )
    st.info(
        "I can help you with academic regulations, "
        "examinations, attendance and fee-related queries."
    )


# Display chat history
for message in st.session_state.messages:
    if message["role"] == "user":
        st.markdown(
            f'<div class="chat-user">👤 <b>You</b><br>'
            f'{message["content"]}</div>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f'<div class="chat-assistant">🤖 <b>College AI</b><br>'
            f'{message["content"]}</div>',
            unsafe_allow_html=True
        )


# Handle suggested question
pending = st.session_state.pop("pending_question", None)

# Chat input
user_query = st.chat_input("Ask your question here...")

query = pending or user_query

if query:
    st.session_state.messages.append({
        "role": "user",
        "content": query
    })

    with st.spinner("AI is thinking..."):
        try:
            result = chatbot.invoke({
                "programme": st.session_state.programme,
                "messages": [("human", query)]
            })

            answer = result["messages"][-1].content

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer
            })

        except Exception as e:
            st.error(f"Something went wrong: {str(e)}")

    st.rerun()
