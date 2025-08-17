import os
import streamlit as st
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage

# -----------------
# Streamlit App Config
# -----------------
st.set_page_config(page_title="⚖️ Citizen Legal Assistant", layout="wide")
st.title("🛡️ Citizen Rights & Legal Filing Assistant")

# -----------------
# Sidebar for API Key and Model Selection
# -----------------
with st.sidebar:
    st.header("🔐 API Settings")
    selected_groq_model = st.selectbox(
        "Groq Model", ["Gemma2-9b-It", "llama3-8b-8192", "llama3-70b-8192"]
    )
    groq_api_key = st.text_input(
        "Enter GROQ API Key",
        type="password",
        value=os.getenv("GROQ_API_KEY", "")
    )

    if not groq_api_key:
        st.warning("Please enter your GROQ API key to continue.")

# -----------------
# Session State
# -----------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# -----------------
# Case Category Selection (Scope)
# -----------------
st.subheader("📌 Select the type of legal help you need:")
case_type = st.selectbox(
    "Choose one:",
    [
        "RTI Filing Help",
        "Consumer Complaint",
        "Divorce Petition Support",
        "FIR Drafting Assistant"
    ]
)

# -----------------
# LLM Setup
# -----------------
if groq_api_key:
    llm = ChatGroq(api_key=groq_api_key, model=selected_groq_model)

    # -----------------
    # Chat Input
    # -----------------
    user_query = st.chat_input(f"💬 Ask your question about {case_type}:")

    if user_query:
        # Add user message to history
        st.session_state.messages.append({"role": "user", "content": user_query})
        st.chat_message("user").markdown(user_query)

        # Prepare the full conversation context
        conversation_history = ""
        for msg in st.session_state.messages:
            speaker = "User" if msg["role"] == "user" else "Assistant"
            conversation_history += f"{speaker}: {msg['content']}\n"

        # Master Prompt for legal assistant
        full_prompt = f"""
You are a **multi-agent Indian legal assistant** specialized in {case_type}.

Your workflow:
1. **FormAgent** → Identify missing details, ask relevant follow-up questions.
2. **LawCheckAgent** → Check applicable Indian laws, cite exact sections/acts.
3. **DocAgent** → Generate a ready-to-use legal draft (letter, petition, complaint).
4. **GuideAgent** → Give clear filing steps (online portals, physical addresses, fees).

Rules:
- Always refer to official acts and sections (e.g., CPA 2019 Sec. 17, RTI Act Sec. 6).
- Use a **simple tone** understandable for a layperson.
- Summarize legal options before giving the final draft.
- If information is incomplete, ask questions before drafting.
- NEVER go outside the chosen case type.

Conversation so far:
{conversation_history}

Now, respond to the last user question, while keeping in mind the entire conversation.
"""

        # -----------------
        # Model Call
        # -----------------
        with st.spinner("⚖️ Preparing your legal guidance..."):
            try:
                response = llm.invoke([HumanMessage(content=full_prompt)])
                reply = response.content

                # Add assistant response to history
                st.session_state.messages.append({"role": "assistant", "content": reply})
                st.chat_message("assistant").markdown(reply)

            except Exception as e:
                st.error(f"❌ Error: {e}")

    # -----------------
    # Show Previous Messages
    # -----------------
    for msg in st.session_state.messages:
        st.chat_message(msg["role"]).markdown(msg["content"])
