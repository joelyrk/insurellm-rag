import os

import gradio as gr

from insurellm.advanced.answer import stream_answer_question
from insurellm.citations import format_sources_markdown


def format_context(context):
    return format_sources_markdown(context)


def chat(history):
    if not history or history[-1].get("role") != "user":
        yield history, "*Ask a question to retrieve context.*"
        return
    last_message = history[-1]["content"]
    prior = history[:-1]
    for answer, context in stream_answer_question(last_message, prior):
        response_history = history + [{"role": "assistant", "content": answer}]
        yield response_history, format_context(context)


def launch_options() -> dict:
    """Return Gradio launch options for desktop or container environments."""
    raw_port = os.getenv("GRADIO_SERVER_PORT", "").strip()
    try:
        server_port = int(raw_port) if raw_port else None
    except ValueError as exc:
        raise ValueError("GRADIO_SERVER_PORT must be an integer") from exc
    inbrowser = os.getenv("GRADIO_INBROWSER", "true").strip().casefold() in {
        "1",
        "true",
        "yes",
        "on",
    }
    return {
        "server_name": os.getenv("GRADIO_SERVER_NAME") or None,
        "server_port": server_port,
        "inbrowser": inbrowser,
    }


def main():
    def put_message_in_chatbot(message, history):
        message = message.strip()
        if not message:
            return "", history
        return "", history + [{"role": "user", "content": message}]

    theme = gr.themes.Soft(font=["Inter", "system-ui", "sans-serif"])

    with gr.Blocks(title="Insurellm Expert Assistant", theme=theme) as ui:
        gr.Markdown("# 🏢 Insurellm Expert Assistant\nAsk me anything about Insurellm!")

        with gr.Row():
            with gr.Column(scale=1):
                chatbot = gr.Chatbot(
                    label="💬 Conversation", height=600, type="messages", show_copy_button=True
                )
                message = gr.Textbox(
                    label="Your Question",
                    placeholder="Ask anything about Insurellm...",
                    show_label=False,
                )

            with gr.Column(scale=1):
                context_markdown = gr.Markdown(
                    label="📚 Retrieved Context",
                    value="*Retrieved context will appear here*",
                    container=True,
                    height=600,
                )

        message.submit(
            put_message_in_chatbot, inputs=[message, chatbot], outputs=[message, chatbot]
        ).then(chat, inputs=chatbot, outputs=[chatbot, context_markdown])

    ui.launch(**launch_options())


if __name__ == "__main__":
    main()
