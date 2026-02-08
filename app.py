"""
Ollama Chatbot - A simple Streamlit chat app using locally running Ollama models.
Make sure Ollama is installed and running (ollama serve) with at least one model pulled.
"""

import io
import tempfile
import streamlit as st
import ollama

# Optional imports for voice and documents
try:
    from streamlit_mic_recorder import mic_recorder
except ImportError:
    mic_recorder = None
try:
    import speech_recognition as sr
except ImportError:
    sr = None
try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None

# Page config - must be first Streamlit command
st.set_page_config(
    page_title="Ollama Chatbot",
    page_icon="🤖",
    layout="centered",
    initial_sidebar_state="expanded",
)

# Custom CSS for a clean, friendly look
st.markdown("""
<style>
    /* Main container */
    .stApp {
        max-width: 900px;
        margin: 0 auto;
    }
    /* Chat messages - subtle cards */
    [data-testid="stChatMessage"] {
        padding: 1rem 1.25rem;
        border-radius: 12px;
        margin-bottom: 0.5rem;
    }
    /* User messages - soft blue tint */
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
        background: linear-gradient(135deg, #e8f4fd 0%, #f0f7ff 100%);
        border: 1px solid #cce5ff;
    }
    /* Assistant messages - soft gray */
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) {
        background: linear-gradient(135deg, #f8f9fa 0%, #f0f2f5 100%);
        border: 1px solid #e9ecef;
    }
    /* Header */
    .main-header {
        text-align: center;
        padding: 1rem 0 1.5rem;
        border-bottom: 2px solid #e9ecef;
        margin-bottom: 1rem;
    }
    .main-header h1 {
        font-size: 1.75rem;
        color: #1a1a2e;
        margin-bottom: 0.25rem;
    }
    .main-header p {
        color: #6c757d;
        font-size: 0.95rem;
    }
    /* Sidebar styling */
    .sidebar .stSelectbox label {
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)


def get_available_models():
    """Fetch list of available Ollama models from local server."""
    try:
        response = ollama.list()
        # ListResponse has .models; each item has .model (string name) or .name
        model_list = getattr(response, "models", None) or response.get("models", [])
        names = []
        for m in model_list:
            if isinstance(m, str):
                names.append(m)
            else:
                # ollama ListResponse.Model uses "model" (str) for the name, not a dict
                name = getattr(m, "model", None) or getattr(m, "name", None)
                if name is None and isinstance(m, dict):
                    name = m.get("model") or m.get("name")
                if name:
                    names.append(name)
        return sorted(names) if names else []
    except Exception as e:
        err = str(e).lower()
        if "failed to connect" in err or "connect" in err:
            st.sidebar.error("Could not connect to Ollama")
            st.sidebar.markdown(
                "**Get Ollama running:**\n"
                "1. [Download & install](https://ollama.com/download) if needed.\n"
                "2. Start Ollama (from Start menu or run `ollama serve` in a terminal).\n"
                "3. Pull a model: `ollama pull llama3.2` or `ollama pull phi3:mini`.\n"
                "4. Click **🔄 Refresh models** below."
            )
        else:
            st.sidebar.error(f"Could not connect to Ollama: {e}")
            st.sidebar.info("Ensure Ollama is running (e.g. `ollama serve`) and you have pulled a model (e.g. `ollama pull llama3.2`).")
        return []


def stream_ollama_response(model: str, messages: list):
    """Generator that yields chunks from Ollama chat stream."""
    try:
        stream = ollama.chat(model=model, messages=messages, stream=True)
        for chunk in stream:
            part = chunk.get("message", {}).get("content", "")
            if part:
                yield part
    except Exception as e:
        err = str(e).lower()
        if "runner process has terminated" in err or "exit status 2" in err or "500" in err:
            yield (
                "**Ollama model runner crashed** (often due to memory or compatibility).\n\n"
                "**Try:**\n"
                "1. **Use a smaller model** — e.g. `ollama pull llama3.2:3b` or `phi3:mini`.\n"
                "2. **Close other apps** to free RAM/VRAM.\n"
                "3. **Update Ollama** and GPU drivers, then restart Ollama.\n"
                "4. **Check logs:** `~/.ollama/logs/server.log` (or Windows: `%USERPROFILE%\\.ollama\\logs\\server.log`).\n\n"
                f"Raw error: `{e}`"
            )
        else:
            yield f"Error: {e}"


def extract_text_from_file(uploaded_file) -> str:
    """Extract text from .txt or .pdf upload. Returns empty string on failure."""
    if PdfReader is None and uploaded_file.type == "application/pdf":
        return ""
    try:
        if uploaded_file.type == "text/plain" or uploaded_file.name.lower().endswith(".txt"):
            return uploaded_file.read().decode("utf-8", errors="replace")
        if uploaded_file.type == "application/pdf" or uploaded_file.name.lower().endswith(".pdf"):
            reader = PdfReader(io.BytesIO(uploaded_file.read()))
            return "\n".join(page.extract_text() or "" for page in reader.pages)
    except Exception:
        pass
    return ""


# Language codes for Google Speech Recognition (language name -> code)
VOICE_LANGUAGES = {
    "English (US)": "en-US",
    "English (UK)": "en-GB",
    "Spanish": "es-ES",
    "French": "fr-FR",
    "German": "de-DE",
    "Arabic": "ar",
    "Hindi": "hi-IN",
    "Portuguese (BR)": "pt-BR",
    "Italian": "it-IT",
    "Turkish": "tr-TR",
    "Urdu": "ur-PK",
}


def transcribe_audio(audio_bytes: bytes, language: str = "en-US") -> tuple[str, str | None]:
    """Transcribe WAV audio bytes to text using SpeechRecognition (Google).
    Returns (transcript, error_message). error_message is None on success."""
    if sr is None:
        return "", "SpeechRecognition not installed."
    if not audio_bytes or len(audio_bytes) < 1000:
        return "", "Recording too short. Speak for 2–3 seconds and try again."
    import os
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        f.write(audio_bytes)
        path = f.name
    try:
        r = sr.Recognizer()
        with sr.AudioFile(path) as source:
            audio_data = r.record(source)
        text = r.recognize_google(audio_data, language=language)
        return (text.strip(), None) if text and text.strip() else ("", "No speech detected.")
    except sr.UnknownValueError:
        return "", "Speech not recognized. Speak clearly in the selected language, for 2–3 seconds, and try again."
    except sr.RequestError as e:
        return "", "Transcription service error (check internet connection)."
    except Exception as e:
        return "", f"Transcription failed: {getattr(e, 'message', str(e))}"
    finally:
        try:
            os.unlink(path)
        except Exception:
            pass


def build_ollama_messages(messages: list, document_context: str = "") -> list:
    """Build message list for Ollama, optionally prepending document context as system message."""
    out = []
    if document_context and document_context.strip():
        out.append({
            "role": "system",
            "content": "The user has provided the following context from their documents. Use it when relevant to answer their questions:\n\n" + document_context.strip(),
        })
    for m in messages:
        out.append({"role": m["role"], "content": m["content"]})
    return out


def main():
    # Header
    st.markdown(
        '<div class="main-header">'
        '<h1>🤖 Ollama Chatbot</h1>'
        '<p>Chat with AI models running locally on your PC</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    # Sidebar: model selection and info
    with st.sidebar:
        st.header("⚙️ Settings")
        models = get_available_models()
        if not models:
            model_name = st.selectbox(
                "Model",
                options=["No models found"],
                disabled=True,
                help="Pull a model in terminal: ollama pull llama3.2",
            )
        else:
            model_name = st.selectbox(
                "Choose model",
                options=models,
                index=0,
                help="Select the Ollama model to use for the chat.",
            )
        st.divider()
        st.caption("💡 **Tip:** Pull new models in terminal with `ollama pull <model_name>`")
        if st.button("🔄 Refresh models"):
            st.rerun()
        if st.button("🗑️ Clear History"):
            st.session_state.messages = []
            st.rerun()
        st.divider()
        with st.expander("ℹ️ About"):
            st.markdown(
                "**About:** This chatbot uses Ollama to run LLMs locally on your machine.\n\n"
                "**How to use:**\n"
                "1. Ensure Ollama is running\n"
                "2. Select a model\n"
                "3. Start chatting"
            )

    # Initialize chat history and optional state
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "document_context" not in st.session_state:
        st.session_state.document_context = ""
    if "show_voice_recorder" not in st.session_state:
        st.session_state.show_voice_recorder = False

    # Voice message & Add documents (above chat)
    col_voice, col_docs = st.columns(2)
    with col_voice:
        with st.expander("🎤 Voice message", expanded=True):
            if mic_recorder is None or sr is None:
                st.caption("Install: `pip install streamlit-mic-recorder SpeechRecognition`")
            else:
                st.caption("Record a short message; it will be sent as text.")
                voice_lang = st.selectbox(
                    "Language",
                    options=list(VOICE_LANGUAGES.keys()),
                    index=0,
                    key="voice_language",
                    help="Select the language you will speak.",
                )
                lang_code = VOICE_LANGUAGES.get(voice_lang, "en-US")
                # Visible Streamlit button so the start action is always clear
                if st.button("🎤 Start voice recording", key="btn_start_voice"):
                    st.session_state.show_voice_recorder = True
                    st.rerun()
                if st.session_state.show_voice_recorder:
                    audio = mic_recorder(
                        start_prompt="⏺️ Start",
                        stop_prompt="⏹️ Stop",
                        format="wav",
                        just_once=True,
                        key="voice_recorder",
                    )
                    if audio and audio.get("bytes"):
                        with st.spinner("Transcribing..."):
                            text, err = transcribe_audio(audio["bytes"], language=lang_code)
                        if err:
                            st.warning(f"**Could not transcribe:** {err}")
                            st.caption("Tips: Speak 2–3 seconds in the selected language; reduce background noise; allow mic; check internet.")
                        elif text:
                            st.session_state.pending_voice_text = text
                            st.session_state.show_voice_recorder = False
                            st.rerun()
                        else:
                            st.warning("No text from recording. Try again with a longer, clearer message.")
                else:
                    st.caption("Click the button above, then use **Start** / **Stop** in the recorder to record.")
    with col_docs:
        with st.expander("📎 Add documents", expanded=False):
            if PdfReader is None:
                st.caption("Install: `pip install pypdf` for PDF support.")
            uploaded = st.file_uploader(
                "Upload .txt or .pdf",
                type=["txt", "pdf"],
                accept_multiple_files=True,
                key="doc_uploader",
            )
            if uploaded:
                parts = []
                for f in uploaded:
                    t = extract_text_from_file(f)
                    if t:
                        parts.append(f"--- {f.name} ---\n{t}")
                if parts:
                    st.session_state.document_context = "\n\n".join(parts)
                    st.success(f"Loaded {len(uploaded)} file(s). Context will be used in replies.")
            if st.session_state.document_context and st.button("Clear documents", key="clear_docs"):
                st.session_state.document_context = ""
                st.rerun()
            if st.session_state.document_context:
                st.caption("Document context is active. Clear above to remove.")

    # Process pending voice text (from previous run)
    if st.session_state.get("pending_voice_text") and models:
        prompt = st.session_state.pop("pending_voice_text", "")
        if prompt:
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)
            ollama_messages = build_ollama_messages(
                st.session_state.messages,
                st.session_state.get("document_context", ""),
            )
            with st.chat_message("assistant"):
                full_response = st.write_stream(
                    stream_ollama_response(model_name, ollama_messages)
                )
            st.session_state.messages.append({"role": "assistant", "content": full_response})
        st.rerun()

    # Show chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Chat input
    if prompt := st.chat_input("Type your message here..."):
        if not models:
            st.warning("No Ollama models available. Pull a model first (e.g. `ollama pull llama3.2`).")
            st.stop()

        # Append user message and show it
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Build message list for Ollama (with optional document context)
        ollama_messages = build_ollama_messages(
            st.session_state.messages,
            st.session_state.get("document_context", ""),
        )

        # Stream assistant response
        with st.chat_message("assistant"):
            full_response = st.write_stream(
                stream_ollama_response(model_name, ollama_messages)
            )

        st.session_state.messages.append({"role": "assistant", "content": full_response})

    # Footer hint
    if not st.session_state.messages:
        st.markdown("---")
        st.caption("👆 Select a model in the sidebar, then type a message above to start chatting.")


if __name__ == "__main__":
    main()
