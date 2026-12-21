import uuid

import streamlit as st
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_community.utilities import GoogleSerperAPIWrapper
from langchain_core.messages import AIMessageChunk, HumanMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import MemorySaver
import os

load_dotenv()

MODEL = "openai/gpt-oss-120b"
SYSTEM_PROMPT = (
    "You are NexaAI, a helpful assistant. Answer naturally and with clear structure. "
    "Explain programming concepts in beginner-friendly language, with code examples. "
    "Use google_search only for current, recent or external facts. "
    "Do not search for greetings, basic programming or general knowledge."
)
SUGGESTIONS = [
    ("💻 Ask me anything about programming.",
     "Explain Python list comprehensions with simple examples."),
    ("🌍 Search the latest information on Google.",
     "Search Google for the latest AI news."),
    ("🧠 Explore AI, Machine Learning and Data Science.",
     "What is the difference between AI, Machine Learning and Data Science?"),
]

st.set_page_config(page_title="Gen ai Chat bot", page_icon="✨", layout="centered")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@400;500;700&display=swap');
html, body, .stApp, .stApp p, .stApp button, .stApp textarea {font-family:'Outfit',sans-serif;}
.stApp {background:radial-gradient(circle at 80% 0%,#1d1650 0,#0a0d1f 45%,#000 100%);}
[data-testid="stHeader"] {background:transparent;}
[data-testid="stSidebar"] {background:#070a18;border-right:1px solid #ffffff18;}
.logo {font-size:2rem;font-weight:700;background:linear-gradient(90deg,#a855f7,#3b82f6);
  -webkit-background-clip:text;color:transparent;}
.hero {text-align:center;padding:3rem 0 2rem;}
.hero h1 {font-size:clamp(1.8rem,5vw,2.8rem);
  background:linear-gradient(90deg,#c084fc,#60a5fa);-webkit-background-clip:text;color:transparent;}
.hero p {color:#aab3d0;}
.stButton button {border-radius:14px;border:1px solid #8b5cf655;background:#ffffff0a;
  transition:all .25s ease;}
.stButton button:hover {border-color:#60a5fa;transform:translateY(-2px);}
.st-key-cards button {min-height:120px;}
[data-testid="stChatMessage"] {width:fit-content;max-width:88%;border-radius:20px;
  border:1px solid #ffffff1a;backdrop-filter:blur(12px);padding:.9rem 1.1rem;}
[class*="st-key-assistant"] [data-testid="stChatMessage"] {background:#ffffff0d;
  border-bottom-left-radius:4px;}
[class*="st-key-user"] [data-testid="stChatMessage"] {margin-left:auto;flex-direction:row-reverse;
  background:linear-gradient(135deg,#6d28d9aa,#2563ebaa);border-bottom-right-radius:4px;}
[data-testid="stChatInput"] {border-radius:18px;border:1px solid #8b5cf666;}
@media (prefers-reduced-motion:reduce) {.stButton button {transition:none;}}
</style>
""", unsafe_allow_html=True)

missing = [k for k in ("GROQ_API_KEY", "SERPER_API_KEY") if not os.getenv(k)]
if missing:
    st.error(f"Add {', '.join(missing)} to your .env file, then restart the app.")
    st.stop()


@tool
def google_search(query: str) -> str:
    """Search Google for current or external information."""
    try:
        return GoogleSerperAPIWrapper().run(query)
    except Exception:
        return "Google Search is unavailable right now. Tell the user this."


@st.cache_resource
def get_agent():
    llm = ChatGroq(model=MODEL, temperature=0.6)
    memory = MemorySaver()
    agent = create_agent(model=llm, tools=[google_search],
                         system_prompt=SYSTEM_PROMPT, checkpointer=memory)
    return agent, memory


agent, memory = get_agent()
state = st.session_state


def new_chat():
    thread_id = str(uuid.uuid4())
    state.chats[thread_id] = []
    state.thread_id = thread_id


def start_new_chat():
    if state.chats[state.thread_id]:  # don't stack up empty chats
        new_chat()


def clear_chat():
    memory.delete_thread(state.thread_id)
    del state.chats[state.thread_id]
    new_chat()


def open_chat(thread_id):
    state.thread_id = thread_id


if "chats" not in state:
    state.chats = {}
    new_chat()

with st.sidebar:
    st.markdown('<div class="logo">✨ Gen AI</div>', unsafe_allow_html=True)
    st.button("➕ New Chat", on_click=start_new_chat, use_container_width=True)
    st.button("🗑️ Clear conversation", on_click=clear_chat, use_container_width=True)
    st.subheader("History")
    for tid, msgs in reversed(list(state.chats.items())):
        if msgs:
            icon = "🟣" if tid == state.thread_id else "💬"
            st.button(f"{icon} {msgs[0]['content'][:30]}", key=f"chat_{tid}",
                      on_click=open_chat, args=(tid,), use_container_width=True)
    st.divider()
    st.caption(f"🤖 AI Model: {MODEL}")
    st.caption("🔎 Google Search: Enabled")
    st.caption("🧠 Memory: Enabled")

messages = state.chats[state.thread_id]
typed = st.chat_input("Message Gen AI...")
prompt = typed or state.pop("suggestion", None)

if not messages and not prompt:
    st.markdown(
        '<div class="hero"><h1>Welcome to Gen AI 👋</h1>'
        '<p>Your intelligent AI assistant, powered by Groq and Google Search.</p></div>',
        unsafe_allow_html=True)
    with st.container(key="cards"):
        for col, (label, question) in zip(st.columns(3), SUGGESTIONS):
            col.button(label, use_container_width=True,
                       on_click=state.__setitem__, args=("suggestion", question))


def bubble(role, index):
    box = st.container(key=f"{role}_{index}")
    return box.chat_message(role, avatar="🧑‍💻" if role == "user" else "✨")


def stream_reply(question, placeholder):
    """Stream the agent's answer; fall back to agent.invoke() if streaming fails."""
    config = {"configurable": {"thread_id": state.thread_id}}
    # Same message id on retry, so memory never stores the question twice.
    inputs = {"messages": [HumanMessage(content=question, id=str(uuid.uuid4()))]}
    text = ""
    try:
        for chunk, _ in agent.stream(inputs, config, stream_mode="messages"):
            if isinstance(chunk, AIMessageChunk) and chunk.text:
                text += str(chunk.text)
                placeholder.markdown(text + " ▌")
    except Exception:
        if text:
            return text + "\n\n⚠️ The response was interrupted. Please ask again."
    if not text:
        text = str(agent.invoke(inputs, config)["messages"][-1].text)
    return text


for i, message in enumerate(messages):
    with bubble(message["role"], i):
        st.markdown(message["content"])

if prompt:
    with bubble("user", len(messages)):
        st.markdown(prompt)
    messages.append({"role": "user", "content": prompt})

    with bubble("assistant", len(messages)):
        placeholder = st.empty()
        try:
            with st.spinner("Thinking..."):
                answer = stream_reply(prompt, placeholder)
        except Exception as error:
            answer = (f"⚠️ I couldn't get a response ({type(error).__name__}). "
                      "Check your API keys and internet connection, then try again.")
        placeholder.markdown(answer)
    messages.append({"role": "assistant", "content": answer})
    st.rerun()  # refresh the sidebar history
