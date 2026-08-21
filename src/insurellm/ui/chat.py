import os
from collections import defaultdict, deque
from collections.abc import Callable
from functools import lru_cache
from threading import Lock
from time import monotonic

import gradio as gr

from insurellm.advanced.answer import stream_answer_question
from insurellm.citations import format_sources_markdown
from insurellm.config import get_settings


class SessionRateLimiter:
    """Small in-memory sliding-window limiter for a single demo instance."""

    def __init__(
        self,
        request_limit: int,
        window_seconds: int,
        *,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        self.request_limit = request_limit
        self.window_seconds = window_seconds
        self.clock = clock
        self._requests: dict[str, deque[float]] = defaultdict(deque)
        self._lock = Lock()

    def allow(self, session_id: str) -> bool:
        now = self.clock()
        cutoff = now - self.window_seconds
        with self._lock:
            for key, timestamps in list(self._requests.items()):
                while timestamps and timestamps[0] <= cutoff:
                    timestamps.popleft()
                if not timestamps:
                    del self._requests[key]

            timestamps = self._requests[session_id]
            if len(timestamps) >= self.request_limit:
                return False
            timestamps.append(now)
            return True


@lru_cache(maxsize=1)
def get_rate_limiter() -> SessionRateLimiter:
    settings = get_settings()
    return SessionRateLimiter(
        settings.chat_rate_limit_requests,
        settings.chat_rate_limit_window_seconds,
    )


def format_context(context):
    return format_sources_markdown(context)


def chat(history, request: gr.Request | None = None):
    if not history or history[-1].get("role") != "user":
        yield history, "*Ask a question to retrieve context.*"
        return
    last_message = history[-1].get("content")
    if not isinstance(last_message, str) or not last_message.strip():
        yield (
            history + [{"role": "assistant", "content": "Please enter a question."}],
            ("*No context was retrieved.*"),
        )
        return
    last_message = last_message.strip()
    settings = get_settings()
    if len(last_message) > settings.chat_max_question_length:
        message = f"Please shorten your question to {settings.chat_max_question_length} characters or fewer."
        yield history + [{"role": "assistant", "content": message}], ("*No context was retrieved.*")
        return
    session_id = request.session_hash if request and request.session_hash else "anonymous"
    if not get_rate_limiter().allow(session_id):
        message = "Too many questions were submitted. Please wait a minute and try again."
        yield history + [{"role": "assistant", "content": message}], ("*No context was retrieved.*")
        return
    prior = history[:-1]
    for answer, context in stream_answer_question(last_message, prior):
        response_history = history + [{"role": "assistant", "content": answer}]
        yield response_history, format_context(context)


def launch_options() -> dict:
    """Return Gradio launch options for desktop or container environments."""
    raw_port = (os.getenv("GRADIO_SERVER_PORT") or os.getenv("PORT") or "").strip()
    try:
        server_port = int(raw_port) if raw_port else None
    except ValueError as exc:
        raise ValueError("GRADIO_SERVER_PORT or PORT must be an integer") from exc
    inbrowser = os.getenv("GRADIO_INBROWSER", "true").strip().casefold() in {
        "1",
        "true",
        "yes",
        "on",
    }
    username = os.getenv("GRADIO_AUTH_USERNAME", "").strip()
    password = os.getenv("GRADIO_AUTH_PASSWORD", "").strip()
    if bool(username) != bool(password):
        raise ValueError("GRADIO_AUTH_USERNAME and GRADIO_AUTH_PASSWORD must be set together")
    return {
        "server_name": os.getenv("GRADIO_SERVER_NAME") or None,
        "server_port": server_port,
        "inbrowser": inbrowser,
        "auth": (username, password) if username else None,
        "show_api": False,
    }


def queue_options() -> dict:
    """Bound public-demo work so traffic cannot create an unlimited queue."""
    settings = get_settings()
    return {
        "api_open": False,
        "max_size": settings.chat_queue_max_size,
        "default_concurrency_limit": settings.chat_concurrency_limit,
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

    ui.queue(**queue_options()).launch(**launch_options())


if __name__ == "__main__":
    main()
