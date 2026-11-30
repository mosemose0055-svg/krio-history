"""Gradio web interface for the Sierra Leone History RAG Assistant."""

import gradio as gr

from models import Result
from rag import MODEL, answer_question, collection
from voice import synthesize_speech, transcribe_audio


def _extract_text(content: object) -> str:
    """Normalize Gradio message content (string or structured content blocks) to plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            item.get("text", "") if isinstance(item, dict) else str(item)
            for item in content
        ]
        return "".join(parts)
    return str(content)


def _normalize_history(history: list[dict] | None) -> list[dict[str, str]]:
    """Convert Gradio chatbot history entries into plain {role, content} dicts."""
    if not history:
        return []
    return [
        {"role": str(msg.get("role", "user")), "content": _extract_text(msg.get("content", ""))}
        for msg in history
        if msg.get("role") in ("user", "assistant")
    ]


def _format_context(chunks: list[Result], max_display: int = 5) -> str:
    """Render retrieved and reranked chunks as Markdown for the side panel."""
    if not chunks:
        return "*No matching context chunks were retrieved.*"

    sections = []
    for idx, chunk in enumerate(chunks[:max_display], start=1):
        source = chunk.metadata.get("source", "Unknown source")
        period = chunk.metadata.get("type", "")
        header = f"### {idx}. {source}" + (f" ({period})" if period else "")
        excerpt = chunk.page_content[:500].strip()
        if len(chunk.page_content) > 500:
            excerpt += "..."
        sections.append(f"{header}\n\n{excerpt}")
    return "\n\n---\n\n".join(sections)


def _maybe_synthesize(text: str, auto_read: bool) -> str | None:
    """Generate TTS audio for a reply when auto-read is enabled."""
    if not auto_read or not text.strip():
        return None
    try:
        return synthesize_speech(text)
    except Exception:
        return None


def chat_turn(
    message: str,
    history: list[dict] | None,
    auto_read: bool = True,
    use_rerank: bool = True,
) -> tuple[str, list[dict], str, str | None]:
    """Handle a single chat submission and return updated history, context, and optional audio."""
    history = list(history or [])
    if not message.strip():
        return "", history, "*Ask a question to view retrieved sources.*", None

    clean_history = _normalize_history(history)
    audio_path: str | None = None
    try:
        answer, chunks = answer_question(message, clean_history, use_rerank=use_rerank)
        context_text = _format_context(chunks)
        audio_path = _maybe_synthesize(answer, auto_read)
    except Exception as exc:
        answer = f"⚠️ The model is temporarily unavailable or returned an error: `{exc}`\n\nPlease try again in a few seconds."
        context_text = "*No context displayed due to an API error.*"

    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": answer})
    return "", history, context_text, audio_path


def voice_turn(
    audio_path: str | None,
    history: list[dict] | None,
    auto_read: bool = True,
    use_rerank: bool = True,
) -> tuple[None, list[dict], str, str | None]:
    """Transcribe voice input with Faster-Whisper and run a RAG chat turn."""
    history = list(history or [])
    if not audio_path:
        return None, history, "*Record or upload audio to ask a question.*", None

    try:
        transcript = transcribe_audio(audio_path)
    except Exception as exc:
        history.append({"role": "assistant", "content": f"⚠️ Voice transcription failed: `{exc}`"})
        return None, history, "*Voice transcription failed.*", None

    if not transcript:
        return None, history, "*No speech detected in the audio.*", None

    _, updated_history, context_text, reply_audio = chat_turn(
        transcript, history, auto_read, use_rerank
    )
    return None, updated_history, context_text, reply_audio


def build_app() -> gr.Blocks:
    """Construct the Gradio Blocks application."""
    with gr.Blocks(title="Sierra Leone History RAG Assistant") as demo:
        gr.Markdown(
            f"# Sierra Leone History RAG Assistant\n"
            f"Model: `{MODEL}` | Indexed chunks: `{collection.count()}`"
        )

        with gr.Row():
            with gr.Column(scale=3):
                chatbot = gr.Chatbot(label="Conversation", height=520)
                with gr.Row():
                    msg_box = gr.Textbox(
                        placeholder="Ask a question about Sierra Leone history...",
                        show_label=False,
                        scale=5,
                    )
                    send_btn = gr.Button("Send", variant="primary", scale=1)
                with gr.Row():
                    audio_input = gr.Audio(
                        sources=["microphone", "upload"],
                        type="filepath",
                        label="Ask by Voice (Faster-Whisper)",
                        scale=4,
                    )
                    voice_btn = gr.Button("Transcribe & Ask", scale=1)
                with gr.Row():
                    auto_read = gr.Checkbox(label="Read answers aloud", value=True, scale=1)
                    use_rerank = gr.Checkbox(
                        label="Rerank results (uncheck for Fast mode)",
                        value=True,
                        scale=1,
                    )
                    audio_output = gr.Audio(
                        label="Assistant Voice",
                        autoplay=True,
                        type="filepath",
                        scale=2,
                    )
                clear_btn = gr.Button("Clear Conversation")

                gr.Examples(
                    examples=[
                        "What evidence exists of the earliest human occupation of Sierra Leone?",
                        "Who was Siaka Stevens and what role did he play in Sierra Leone's history?",
                        "How was Freetown founded as the Province of Freedom?",
                    ],
                    inputs=msg_box,
                )

            with gr.Column(scale=2):
                context_md = gr.Markdown(
                    value="*Retrieved and reranked context chunks will appear here.*",
                    label="Retrieved Context",
                )

        send_btn.click(
            fn=chat_turn,
            inputs=[msg_box, chatbot, auto_read, use_rerank],
            outputs=[msg_box, chatbot, context_md, audio_output],
        )
        msg_box.submit(
            fn=chat_turn,
            inputs=[msg_box, chatbot, auto_read, use_rerank],
            outputs=[msg_box, chatbot, context_md, audio_output],
        )
        voice_btn.click(
            fn=voice_turn,
            inputs=[audio_input, chatbot, auto_read, use_rerank],
            outputs=[audio_input, chatbot, context_md, audio_output],
        )
        clear_btn.click(
            fn=lambda: ("", [], "*Retrieved and reranked context chunks will appear here.*", None),
            outputs=[msg_box, chatbot, context_md, audio_output],
        )

    return demo


if __name__ == "__main__":
    app = build_app()
    app.launch(inbrowser=True)
