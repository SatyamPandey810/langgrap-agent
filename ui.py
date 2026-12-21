import streamlit as st

st.set_page_config(page_title="College Assistant", page_icon="🎓", layout="centered")

PROGRAMMES = ["BCA", "BBA", "B.com"]
CATEGORY_LABEL = {
    "academic": "📘 Academic handbook",
    "fee": "💰 Fee structure",
    "general": "💬 General",
}
EXAMPLES = [
    "What is the minimum attendance required?",
    "What is the late fee payment charge?",
    "How does the grading system work?",
]


@st.cache_resource(show_spinner="Loading documents and models (first run only)...")
def get_app():
    from main import build_app
    return build_app()


# ---------- Sidebar ----------
with st.sidebar:
    st.header("🎓 Student profile")
    programme = st.selectbox("Your programme", PROGRAMMES)
    st.caption("Answers are tailored to this programme.")

    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.caption("Powered by LangGraph · FAISS · Ollama (llama3.2)")

# ---------- Load backend ----------
try:
    rag_app = get_app()
except FileNotFoundError as e:
    st.error(f"{e}\n\nPlace `academics_handbook.pdf` and `fee_structure.pdf` next to `app.py`.")
    st.stop()
except Exception as e:
    st.error(f"Could not start the assistant: {e}\n\nIs Ollama running with `llama3.2` pulled?")
    st.stop()

# ---------- Chat state ----------
if "messages" not in st.session_state:
    st.session_state.messages = []

st.title("College Assistant")
st.caption(f"Ask about academic rules or fees · Programme: **{programme}**")


def render_message(msg):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("query_type"):
            st.caption(f"Source: {CATEGORY_LABEL.get(msg['query_type'], msg['query_type'])}")
            ctx = msg.get("context")
            if ctx and ctx != "NO_RETRIEVAL_NEEDED":
                with st.expander("View retrieved context"):
                    st.text(ctx)


for m in st.session_state.messages:
    render_message(m)

# Example prompts when chat is empty
pending = None
if not st.session_state.messages:
    st.markdown("**Try asking:**")
    cols = st.columns(len(EXAMPLES))
    for col, ex in zip(cols, EXAMPLES):
        if col.button(ex, use_container_width=True):
            pending = ex

user_query = st.chat_input("Type your question...") or pending

if user_query:
    user_msg = {"role": "user", "content": user_query}
    st.session_state.messages.append(user_msg)
    render_message(user_msg)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                result = rag_app.invoke(
                    {"programme": programme, "messages": [("human", user_query)]}
                )
                answer = result["messages"][-1].content
                bot_msg = {
                    "role": "assistant",
                    "content": answer,
                    "query_type": result.get("query_type"),
                    "context": result.get("retrieved_context"),
                }
            except Exception as e:
                bot_msg = {"role": "assistant", "content": f"⚠️ Something went wrong: {e}"}

        st.session_state.messages.append(bot_msg)
    st.rerun()