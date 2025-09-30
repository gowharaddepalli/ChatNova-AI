import streamlit as st
import requests
from pathlib import Path

API_URL = "http://localhost:8000/chat"
st.set_page_config(page_title="Advanced AI Chatbot", layout="wide")

st.title("🤖 Advanced AI Chatbot")

if "history" not in st.session_state:
    st.session_state.history = []

# Upload PDFs for Knowledge Base
uploaded_files = st.file_uploader("Upload PDFs to KB", accept_multiple_files=True, type=["pdf"])
for f in uploaded_files:
    save_path = Path("data/kb_docs") / f.name
    with open(save_path, "wb") as out:
        out.write(f.read())
    st.success(f"Saved {f.name} to KB!")

# Chat input
input_container = st.empty()
user_input = input_container.text_input("You:", key="input_text")
if st.button("Send") and user_input:
    try:
        response = requests.post(API_URL, json={"message": user_input}).json()
        st.session_state.history.append(("You", user_input))
        st.session_state.history.append(("Bot", response["reply"]))
        input_container.text_input("You:", value="", key="input_text")  # clear input
    except Exception as e:
        st.error(f"Error: {e}")

# Display chat
for sender, msg in st.session_state.history:
    if sender == "Bot":
        st.markdown(f"**Bot:** {msg}")
    else:
        st.markdown(f"**You:** {msg}")
