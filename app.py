"""Streamlit frontend for Pip, the friendly RAG document assistant."""

from __future__ import annotations

import io
import re
import uuid
from typing import Any

import streamlit as st
from dotenv import load_dotenv

from src.embeddings import EmbeddingModel
from src.rag_pipeline import DEFAULT_GROQ_MODEL, RAGPipeline
from src.vector_store import SearchResult

load_dotenv()

ASSISTANT_AVATAR = "assets/pip_avatar.png"

AVAILABLE_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
    "allam-2-7b",
]

STARTER_PROMPTS = {
    ":orange[:material/auto_awesome:] Quick summary": "Give me a friendly, concise summary of the uploaded document.",
    ":green[:material/lightbulb:] Key takeaways": "What are the most important points and key takeaways?",
    ":blue[:material/menu_book:] Main topics": "List the main topics or sections covered in this document.",
    ":violet[:material/quiz:] Study questions": "Suggest 3 helpful questions I can ask about this document.",
}

st.set_page_config(
    page_title="Pip · your document buddy",
    page_icon=ASSISTANT_AVATAR,
    layout="centered",
)


@st.cache_resource(show_spinner=False)
def get_embedder() -> EmbeddingModel:
    """Load and cache the SentenceTransformer embedding model once."""
    return EmbeddingModel()


def get_pipeline(model: str) -> RAGPipeline:
    """Return the session RAGPipeline synced with the selected Groq model."""
    if st.session_state.pipeline is None:
        st.session_state.pipeline = RAGPipeline(
            groq_model=model,
            embedder=get_embedder(),
        )
    else:
        st.session_state.pipeline.groq_model = model
    return st.session_state.pipeline


_SPEAK_BUTTON = st.components.v2.component(
    "pip_speak_button",
    html="""
<button id="speak-btn" type="button" class="speak-btn" aria-label="Read answer aloud">
  <svg viewBox="0 0 24 24" width="15" height="15" fill="currentColor" aria-hidden="true">
    <path d="M3 9v6h4l5 5V4L7 9H3zm13.5 3c0-1.77-1.02-3.29-2.5-4.03v8.05c1.48-.73 2.5-2.25 2.5-4.02zM14 3.23v2.06c2.89.86 5 3.54 5 6.71s-2.11 5.85-5 6.71v2.06c4.01-.91 7-4.49 7-8.77s-2.99-7.86-7-8.77z"/>
  </svg>
  <span id="speak-label">Listen</span>
</button>
""",
    css="""
.speak-btn {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 5px 12px;
  border-radius: var(--st-button-radius, 9999px);
  border: 1px solid var(--st-border-color, #e5ddcf);
  background: var(--st-secondary-background-color, #f2ede3);
  color: var(--st-text-color, #1f1a14);
  font-family: var(--st-font, sans-serif);
  font-size: 13px;
  font-weight: 500;
  cursor: pointer;
  line-height: 1.4;
  transition: border-color 0.15s ease, color 0.15s ease;
}
.speak-btn:hover,
.speak-btn.speaking {
  border-color: var(--st-primary-color, #c2410c);
  color: var(--st-primary-color, #c2410c);
}
.speak-btn:focus-visible {
  outline: 2px solid var(--st-primary-color, #c2410c);
  outline-offset: 2px;
}
.speak-btn:disabled {
  opacity: 0.5;
  cursor: not-allowed;
}
""",
    js="""
export default function (component) {
  const { data, parentElement } = component;
  const btn = parentElement.querySelector("#speak-btn");
  const label = parentElement.querySelector("#speak-label");
  if (!btn || !label) return;

  const text = (data && data.text) ? String(data.text).trim() : "";

  if (!("speechSynthesis" in window)) {
    btn.disabled = true;
    label.textContent = "Voice unsupported";
    return;
  }

  let isSpeaking = false;

  const setIdle = () => {
    isSpeaking = false;
    btn.classList.remove("speaking");
    label.textContent = "Listen";
    btn.setAttribute("aria-label", "Read answer aloud");
    if (window.__pipActiveStop === stopSpeaking) {
      window.__pipActiveStop = null;
    }
  };

  const stopSpeaking = () => {
    window.speechSynthesis.cancel();
    setIdle();
  };

  btn.onclick = () => {
    if (isSpeaking) {
      stopSpeaking();
      return;
    }
    if (!text) return;

    if (typeof window.__pipActiveStop === "function") {
      window.__pipActiveStop();
    } else {
      window.speechSynthesis.cancel();
    }

    const utterance = new SpeechSynthesisUtterance(text);
    utterance.rate = 1.0;
    utterance.onend = setIdle;
    utterance.onerror = setIdle;

    isSpeaking = true;
    btn.classList.add("speaking");
    label.textContent = "Stop";
    btn.setAttribute("aria-label", "Stop reading aloud");
    window.__pipActiveStop = stopSpeaking;
    window.speechSynthesis.speak(utterance);
  };

  return () => {
    if (isSpeaking) {
      window.speechSynthesis.cancel();
      if (window.__pipActiveStop === stopSpeaking) {
        window.__pipActiveStop = null;
      }
    }
  };
}
""",
)


def _clean_for_speech(markdown_text: str) -> str:
    """Strip Markdown punctuation so text-to-speech reads cleanly."""
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", markdown_text)
    cleaned = re.sub(r"【[^】]*】", "", cleaned)
    cleaned = re.sub(r"[`*_>#~]", "", cleaned)
    return " ".join(cleaned.split())


def render_message_actions(answer_text: str, msg_id: str) -> None:
    """Render the voice read-aloud button and feedback controls for a reply."""
    spoken_text = _clean_for_speech(answer_text)
    with st.container(horizontal=True, vertical_alignment="center"):
        _SPEAK_BUTTON(data={"text": spoken_text}, key=f"speak_{msg_id}")
        st.feedback("thumbs", key=f"feedback_{msg_id}", persist_state="session")


def render_sources(sources: list[SearchResult]) -> None:
    """Display retrieved document chunks and page citations."""
    if not sources:
        return
    with st.expander(f"Pages I checked ({len(sources)})", icon=":material/menu_book:"):
        for idx, item in enumerate(sources, start=1):
            chunk = item.chunk
            st.markdown(
                f"**[{idx}] {chunk.file_name}** · Page {chunk.page_number} "
                f"· Match {item.score:.0%}"
            )
            st.caption(chunk.text)


def _named_buffer(name: str, data: bytes) -> io.BytesIO:
    """Create a seekable in-memory stream preserving the original PDF filename."""
    buf = io.BytesIO(data)
    buf.name = name
    return buf


def _sync_documents(
    uploaded_files: list[Any],
    model: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[str]:
    """Automatically index uploaded PDFs when added, removed, or re-chunked."""
    sidebar_entries = [(f.name, f.size, f.getvalue()) for f in uploaded_files]
    all_entries = [*sidebar_entries, *st.session_state.chat_files]
    signature = (
        tuple((name, size) for name, size, _ in all_entries),
        chunk_size,
        chunk_overlap,
    )

    if signature == st.session_state.indexed_sig:
        return []

    pipeline = get_pipeline(model)
    pipeline.reset()

    if not all_entries:
        st.session_state.indexed_sig = signature
        st.session_state.indexed_names = []
        return []

    newly_added = [
        name
        for name, size, _ in all_entries
        if (name, size) not in st.session_state.seen_files
    ]
    buffers = [_named_buffer(name, data) for name, _, data in all_entries]
    pipeline.ingest_pdfs(
        buffers,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    for name, size, _ in all_entries:
        st.session_state.seen_files.add((name, size))
    st.session_state.indexed_sig = signature
    st.session_state.indexed_names = list(dict.fromkeys(name for name, _, _ in all_entries))
    return newly_added


def _run_rag_turn(
    pipeline: RAGPipeline,
    user_text: str,
    top_k: int,
    show_user_bubble: bool = True,
) -> None:
    """Execute retrieval + streamed Groq response and append to chat history."""
    if show_user_bubble:
        st.session_state.messages.append(
            {"id": uuid.uuid4().hex, "role": "user", "content": user_text}
        )
        with st.chat_message("user"):
            st.markdown(user_text)

    with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
        try:
            with st.status(":shimmer[Looking through your pages...]", type="compact") as status:
                stream, sources = pipeline.stream_answer(user_text, top_k=top_k)
                status.update(
                    label=f"Checked {len(sources)} helpful snippet{'s' if len(sources) != 1 else ''}",
                    state="complete",
                )

            answer = st.write_stream(stream, cursor=":primary[▍]")
            render_sources(sources)

            msg_id = uuid.uuid4().hex
            render_message_actions(answer, msg_id)
            st.session_state.messages.append(
                {
                    "id": msg_id,
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                }
            )
        except Exception as exc:
            st.error(
                f"Oops — I ran into a snag while answering: {exc}",
                icon=":material/error:",
            )


# --- Session state initialization ---
if "pipeline" not in st.session_state:
    st.session_state.pipeline = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "chat_files" not in st.session_state:
    st.session_state.chat_files = []
if "seen_files" not in st.session_state:
    st.session_state.seen_files = set()
if "indexed_sig" not in st.session_state:
    st.session_state.indexed_sig = None
if "indexed_names" not in st.session_state:
    st.session_state.indexed_names = []

# --- Header ---
with st.container(horizontal=True, vertical_alignment="center"):
    st.image(ASSISTANT_AVATAR, width=64, alt="Pip the red panda reading a book")
    st.title("Pip · your document buddy")
st.caption(
    "Drop any PDF and I'll read it page by page, summarize what matters, "
    "and answer your questions with page citations."
)

# --- Sidebar: friendly status + upload + collapsed settings ---
model_options = list(dict.fromkeys([DEFAULT_GROQ_MODEL, *AVAILABLE_MODELS]))

with st.sidebar:
    sidebar_card = st.container(border=True)

    st.subheader("Your documents", icon=":material/folder_open:")
    uploaded_pdfs = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        help="No extra buttons needed — I'll start reading as soon as you drop a PDF.",
    )

    with st.expander("Reading settings", icon=":material/tune:"):
        selected_model = st.selectbox("Groq model", options=model_options, index=0)
        chunk_size = st.slider("Chunk size (chars)", min_value=300, max_value=2000, value=1000, step=100)
        chunk_overlap = st.slider(
            "Chunk overlap (chars)",
            min_value=0,
            max_value=min(400, chunk_size - 50),
            value=150,
            step=50,
        )
        top_k = st.slider("Snippets per answer", min_value=1, max_value=10, value=4)

# --- Cozy welcome card + main dropzone when no PDFs are uploaded yet ---
if not uploaded_pdfs and not st.session_state.chat_files:
    if not st.session_state.messages:
        with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
            st.markdown(
                "Hi there! I'm **Pip**, your cozy reading buddy. "
                "Drop a PDF right below (or attach one in the chat bar) — "
                "I'll read it right away and give you an instant overview!"
            )

    with st.container(border=True):
        main_uploaded = st.file_uploader(
            "Drop a PDF here and I'll read it right away",
            type=["pdf"],
            accept_multiple_files=True,
            key="main_pdf_uploader",
        )
        if main_uploaded:
            existing = {(name, size) for name, size, _ in st.session_state.chat_files}
            for f in main_uploaded:
                entry = (f.name, f.size, f.getvalue())
                if (entry[0], entry[1]) not in existing:
                    st.session_state.chat_files.append(entry)
                    existing.add((entry[0], entry[1]))

# --- Auto-index any uploaded PDFs (zero button clicks) ---
new_files: list[str] = []
if uploaded_pdfs or st.session_state.chat_files or st.session_state.indexed_sig is not None:
    with st.spinner("Pip is reading your document pages..."):
        new_files = _sync_documents(
            uploaded_files=uploaded_pdfs or [],
            model=selected_model,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

# --- Populate sidebar buddy status card ---
with sidebar_card:
    chunk_total = (
        st.session_state.pipeline.indexed_chunks
        if st.session_state.pipeline is not None
        else 0
    )
    if chunk_total > 0:
        st.badge(f"Ready · {chunk_total} chunks", icon=":material/check_circle:", color="green")
        for doc_name in st.session_state.indexed_names:
            st.caption(f":material/description: {doc_name}")
    else:
        st.badge("Waiting for a PDF", icon=":material/pets:", color="orange")
        st.caption("Drop a file anytime to begin.")

# --- Chat history ---
for msg in st.session_state.messages:
    avatar = ASSISTANT_AVATAR if msg["role"] == "assistant" else None
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])
        render_sources(msg.get("sources", []))
        if msg["role"] == "assistant":
            render_message_actions(msg["content"], msg["id"])

# --- Quick follow-up suggestion pills when ready ---
prompt_text: str | None = None
suggestion_slot = st.empty()

if st.session_state.indexed_names and not new_files:
    last_id = st.session_state.messages[-1]["id"] if st.session_state.messages else "empty"
    picked = suggestion_slot.pills(
        "Helpful prompts",
        list(STARTER_PROMPTS.keys()),
        label_visibility="collapsed",
        key=f"pills_{last_id}",
    )
    if picked:
        prompt_text = STARTER_PROMPTS[picked]
        suggestion_slot.empty()

# --- Chat input supporting text, PDF attachments, and voice mic ---
submission = st.chat_input(
    "Ask Pip by typing, attaching a PDF, or using the mic...",
    accept_file="multiple",
    file_type=["pdf"],
    accept_audio=True,
    submit_mode="stop",
)

if submission:
    if submission.files:
        added_from_chat = False
        existing = {(name, size) for name, size, _ in st.session_state.chat_files}
        for file_obj in submission.files:
            entry = (file_obj.name, file_obj.size, file_obj.getvalue())
            if (entry[0], entry[1]) not in existing:
                st.session_state.chat_files.append(entry)
                existing.add((entry[0], entry[1]))
                added_from_chat = True
        if added_from_chat:
            with st.spinner("Pip is reading your attached PDF(s)..."):
                _sync_documents(
                    uploaded_files=uploaded_pdfs or [],
                    model=selected_model,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                )

    typed_text = (submission.text or "").strip()
    spoken_query = ""
    if submission.audio:
        try:
            pipeline = get_pipeline(selected_model)
            with st.spinner("Pip is listening to your voice prompt..."):
                spoken_query = pipeline.transcribe_audio(
                    submission.audio.getvalue(),
                    getattr(submission.audio, "name", "voice.wav"),
                )
            if not spoken_query and not typed_text:
                st.warning(
                    "I couldn't hear any words in that recording — try speaking a bit closer to your mic.",
                    icon=":material/mic_off:",
                )
        except Exception as exc:
            st.error(
                f"Could not transcribe voice prompt: {exc}",
                icon=":material/error:",
            )

    prompt_text = " ".join(part for part in (typed_text, spoken_query) if part).strip()
    if not prompt_text and submission.files:
        names = ", ".join(f.name for f in submission.files)
        prompt_text = f"Give me a friendly overview of {names} with key takeaways."
    if prompt_text:
        suggestion_slot.empty()

# --- Instant response on newly uploaded PDFs, or answer user prompt ---
if new_files and not prompt_text:
    pipeline = get_pipeline(selected_model)
    auto_query = (
        f"Warmly introduce what you found in {', '.join(new_files)} with a concise "
        "3-bullet summary and the main topics."
    )
    _run_rag_turn(pipeline, auto_query, top_k=top_k, show_user_bubble=False)
elif prompt_text:
    pipeline = get_pipeline(selected_model)
    _run_rag_turn(pipeline, prompt_text, top_k=top_k, show_user_bubble=True)
