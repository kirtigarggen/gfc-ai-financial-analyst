import os
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

st.set_page_config(
    page_title="GFC AI Financial Analyst | BCG GenAI Prototype",
    page_icon="ðŸ“Š",
    layout="wide"
)

@st.cache_data
def load_data():
    return pd.read_csv("financial_data_2023_2025.csv")

df = load_data()

with st.sidebar:
    st.title("âš™ï¸ Settings")
    default_key = os.getenv("GROQ_API_KEY", "")
    groq_api_key = st.text_input(
        "Groq API Key",
        value=default_key,
        type="password",
        placeholder="gsk_..."
    )
    model_name = st.selectbox(
        "Select Groq Model",
        ("llama-3.3-70b-versatile", "llama-3.1-8b-instant")
    )
    st.divider()
    st.markdown("### ðŸ“Š Dataset Scope")
    st.caption("SEC 10-K Filings (**FY 2023 â€“ FY 2025**) for **Microsoft**, **Tesla**, and **Apple** ($ in Millions).")
    if st.button("Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

st.title("ðŸ“Š GFC AI Financial Analyst")
st.caption("Interactive Corporate Financial Intelligence powered by **Groq LLM** & **Verified 10-K Metrics** (BCG GenAI Consulting Prototype)")

with st.expander("ðŸ“ˆ Explore Verified 10-K Financial Data & Charts (FY 2023â€“2025)", expanded=False):
    tab_table, tab_charts = st.tabs(("ðŸ“‹ Financial Metrics Table", "ðŸ“Š Visual Comparison"))
    with tab_table:
        st.dataframe(df, use_container_width=True, hide_index=True)
    with tab_charts:
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Total Revenue ($ Millions)**")
            st.bar_chart(df.pivot(index="Fiscal_Year", columns="Company", values="Total_Revenue_M"))
        with col2:
            st.markdown("**Net Income ($ Millions)**")
            st.bar_chart(df.pivot(index="Fiscal_Year", columns="Company", values="Net_Income_M"))

table_md = df.to_markdown(index=False)

SYSTEM_PROMPT = f"""You are a Senior Financial Data Analyst on BCG's GenAI Consulting team supporting Global Finance Corp. (GFC).
Answer user questions strictly using the verified SEC 10-K financial dataset below (all dollar amounts are in $ Millions):

{table_md}

Guidelines:
1. Only use the exact figures from the table above. Never invent or guess numbers.
2. If asked about a company or year outside this dataset, politely state what is available (Microsoft, Tesla, Apple for FY 2023-2025).
3. Structure every answer clearly:
   - **Key Takeaway:** 1-2 sentence direct answer.
   - **Financial Breakdown:** Exact numbers, YoY growth %, and margins.
   - **Strategic Insight:** Brief consulting takeaway on business health.
4. Keep the tone professional, clear, and easy to understand."""

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hi! I am the **GFC AI Financial Analyst**. Ask me anything about **Microsoft, Tesla, or Apple's** FY 2023â€“2025 financial performance, growth trends, profit margins, or cash flows!"
        }
    ]

st.markdown("**ðŸ’¡ Quick Questions:**")
cols = st.columns(3)
quick_questions = (
    "Compare Microsoft, Tesla, and Apple's FY 2025 revenue and net profit margins.",
    "How did Tesla's net income and revenue change from 2023 to 2025?",
    "Which company had the strongest operating cash flow growth between 2023 and 2025?"
)

clicked_q = None
for i, q_text in enumerate(quick_questions):
    if cols[i].button(q_text, use_container_width=True):
        clicked_q = q_text

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

prompt = clicked_q or st.chat_input("Ask a question about Microsoft, Tesla, or Apple...")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        if not groq_api_key:
            st.warning("âš ï¸ Please enter your **Groq API Key** in the left sidebar to start chatting.")
        else:
            try:
                client = Groq(api_key=groq_api_key)
                messages_payload = list(({"role": "system", "content": SYSTEM_PROMPT},)) + [
                    {"role": m["role"], "content": m["content"]}
                    for m in st.session_state.messages
                ]
                stream = client.chat.completions.create(
                    model=model_name,
                    messages=messages_payload,
                    temperature=0.2,
                    max_tokens=1024,
                    stream=True
                )
                reply = st.write_stream(
                    chunk.choices[0].delta.content
                    for chunk in stream
                    if chunk.choices[0].delta.content
                )
                st.session_state.messages.append({"role": "assistant", "content": reply})
            except Exception as e:
                st.error(f"API Error: {e}")
