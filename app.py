# app.py - "Chat with your PDF" using Streamlit + Groq (free tier)
# Run locally with:  streamlit run app.py

import re
import streamlit as st
from groq import Groq
from pypdf import PdfReader

# ---------- Settings you can tweak ----------
TOP_PAGES = 5            # how many of the most relevant pages to send to the model
MAX_CONTEXT_CHARS = 12000  # keeps requests small enough for free-tier limits
# Words in a model name that tell us it is NOT a text chat model
NON_CHAT_WORDS = ["whisper", "tts", "orpheus", "playai", "guard"]

st.set_page_config(page_title="Chat with your PDF", page_icon="📄")
st.title("📄 Chat with your PDF")
st.caption("Answers come only from your PDF, with page numbers. Powered by Groq.")

# ---------- 1. Read the API key from Streamlit secrets ----------
try:
    api_key = st.secrets.get("GROQ_API_KEY", "")
except Exception:  # no secrets file at all
    api_key = ""

if not api_key:
    st.warning(
        "🔑 No Groq API key found. Add **GROQ_API_KEY** to your Streamlit secrets "
        "(see the setup instructions), then reload this page."
    )
    st.stop()  # nothing else can work without a key

client = Groq(api_key=api_key)


# ---------- 2. Get the list of chat models from Groq ----------
@st.cache_data(ttl=3600)  # remember the list for 1 hour so we don't call Groq every click
def get_chat_models(_key_hint: str) -> list[str]:
    models = client.models.list().data
    names = []
    for m in models:
        if getattr(m, "active", True) is False:
            continue  # skip models Groq has switched off
        if any(word in m.id.lower() for word in NON_CHAT_WORDS):
            continue  # skip speech and safety models
        names.append(m.id)
    return sorted(names)


try:
    model_names = get_chat_models(api_key[-4:])
except Exception as err:
    st.error(f"Could not load models from Groq. Is your API key correct?\n\nDetails: {err}")
    st.stop()

if not model_names:
    st.error("Groq returned no chat models right now. Please try again later.")
    st.stop()


# ---------- 3. Read the PDF page by page ----------
@st.cache_data  # the same file is only read once
def read_pdf(file_bytes: bytes) -> list[tuple[int, str]]:
    import io
    reader = PdfReader(io.BytesIO(file_bytes))
    pages = []
    for number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append((number, text))  # keep the page number with its text
    return pages


def words(text: str) -> set[str]:
    """Lower-case words of 3+ letters, used for simple keyword matching."""
    return set(re.findall(r"[a-z0-9]{3,}", text.lower()))


def find_relevant_pages(pages, question):
    """Score each page by how many question words it contains; keep the best ones."""
    q_words = words(question)
    scored = [(len(q_words & words(text)), num, text) for num, text in pages]
    scored.sort(key=lambda item: item[0], reverse=True)
    best = scored[:TOP_PAGES]
    best.sort(key=lambda item: item[1])  # put them back in page order
    context, used = "", 0
    for _, num, text in best:
        chunk = f"\n\n[Page {num}]\n{text}"
        if used + len(chunk) > MAX_CONTEXT_CHARS:
            chunk = chunk[: MAX_CONTEXT_CHARS - used]  # trim to stay under the limit
        context += chunk
        used += len(chunk)
        if used >= MAX_CONTEXT_CHARS:
            break
    return context


# ---------- 4. Sidebar: upload PDF and choose model ----------
with st.sidebar:
    uploaded = st.file_uploader("Upload one PDF", type="pdf")
    model = st.selectbox("Choose a free Groq model", model_names)
    if st.button("Clear chat"):
        st.session_state.messages = []

if uploaded is None:
    st.info("👈 Upload a PDF in the sidebar to start chatting.")
    st.stop()

try:
    pages = read_pdf(uploaded.getvalue())
except Exception:
    st.error("Sorry, this file could not be opened. Is it a valid, unlocked PDF?")
    st.stop()

if not pages:
    st.warning(
        "This PDF has no readable text. It may be a scanned image. "
        "Please upload a PDF with selectable text."
    )
    st.stop()

st.success(f"Loaded **{uploaded.name}** ({len(pages)} pages with text).")

# ---------- 5. The chat ----------
# Start a fresh chat whenever a different PDF is uploaded
if st.session_state.get("pdf_name") != uploaded.name:
    st.session_state.pdf_name = uploaded.name
    st.session_state.messages = []
st.session_state.setdefault("messages", [])

for msg in st.session_state.messages:  # show earlier messages
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

question = st.chat_input("Ask a question about your PDF")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # Strict instructions: use only the PDF, cite pages, admit when unsure
    system_prompt = (
        "You answer questions using ONLY the PDF excerpts below. Each excerpt starts "
        "with its page number like [Page 3]. Rules:\n"
        "1. Use only facts found in the excerpts. Never use outside knowledge.\n"
        "2. End your answer with the page number(s) you used, e.g. (Source: page 3, 5).\n"
        "3. If the answer is not in the excerpts, reply exactly: "
        "\"I couldn't find that in the PDF.\"\n\n"
        f"PDF EXCERPTS:{find_relevant_pages(pages, question)}"
    )
    # Send the last few chat turns too, so follow-up questions make sense
    history = st.session_state.messages[-6:]

    with st.chat_message("assistant"):
        try:
            with st.spinner("Reading your PDF..."):
                response = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "system", "content": system_prompt}] + history,
                    temperature=0,  # 0 = stick to the facts, no creativity
                )
            answer = response.choices[0].message.content
        except Exception as err:
            answer = f"⚠️ The model could not answer (it may be busy or rate-limited). Try another model.\n\nDetails: {err}"
        st.markdown(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})
