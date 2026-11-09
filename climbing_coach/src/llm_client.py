"""
llm_client.py
--------------
Thin OpenAI-compatible API wrapper (model, conversation history, calls).
Split out of climbing_coach.py so a provider swap (e.g. to DeepInfra)
only touches this file.
"""

from __future__ import annotations

import logging

from openai import OpenAI

log = logging.getLogger("climbing_coach")
log.addHandler(logging.NullHandler())

# ---------------------------------------------------------------------------
# LLMClient
# ---------------------------------------------------------------------------

class LLMClient:
    """
    Thin wrapper around an OpenAI-compatible chat API.
    Maintains message history for the current session.
    Model-agnostic: works with OpenRouter, OpenAI, Groq, etc.
    """

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        max_tokens: int = 1024,
        temperature: float = 0.7,
    ):
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self._client = OpenAI(api_key=api_key, base_url=base_url)
        self._history: list[dict] = []    # user/assistant turns only
        self._system: str = ""

    # ------------------------------------------------------------------
    # Session management
    # ------------------------------------------------------------------

    def set_system(self, system_prompt: str) -> None:
        """Set (or replace) the system prompt for the current session."""
        self._system = system_prompt

    def reset_history(self) -> None:
        """Clear conversation history (start a new session)."""
        self._history = []

    @property
    def history(self) -> list[dict]:
        return list(self._history)

    # ------------------------------------------------------------------
    # Core call
    # ------------------------------------------------------------------

    def chat(self, user_message: str) -> str:
        """
        Send a user message, get the assistant reply, update history.
        Returns the assistant's text response.
        """
        self._history.append({"role": "user", "content": user_message})

        messages = []
        if self._system:
            messages.append({"role": "system", "content": self._system})
        messages.extend(self._history)

        response = self._client.chat.completions.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            messages=messages,
        )
        reply = response.choices[0].message.content
        self._history.append({"role": "assistant", "content": reply})
        return reply

    def chat_stream(self, user_message: str):
        """
        Send a user message, yield the assistant reply incrementally as it is
        generated, and update history once the stream completes.
        """
        self._history.append({"role": "user", "content": user_message})

        messages = []
        if self._system:
            messages.append({"role": "system", "content": self._system})
        messages.extend(self._history)

        stream = self._client.chat.completions.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            messages=messages,
            stream=True,
        )

        chunks: list[str] = []
        for event in stream:
            delta = event.choices[0].delta.content
            if delta:
                chunks.append(delta)
                yield delta

        self._history.append({"role": "assistant", "content": "".join(chunks)})

    # ------------------------------------------------------------------
    # Tool-calling (agentic loop)
    # ------------------------------------------------------------------

    def _messages_with_system(self) -> list[dict]:
        messages = []
        if self._system:
            messages.append({"role": "system", "content": self._system})
        messages.extend(self._history)
        return messages

    def chat_tools(self, user_message: str, tools: list[dict] | None = None) -> tuple:
        """Append a user message, run one LLM round with optional tools.
        Returns (content, tool_calls) where tool_calls is a list of
        {"id", "name", "arguments"} (arguments = raw JSON string).
        """
        self._history.append({"role": "user", "content": user_message})
        return self.call_round(tools)

    def call_round(self, tools: list[dict] | None = None) -> tuple:
        """One LLM round on the current history (no new user message).
        Used to continue the agentic loop after add_tool_results()."""
        kwargs = {}
        if tools:
            kwargs["tools"] = tools
        response = self._client.chat.completions.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            messages=self._messages_with_system(),
            **kwargs,
        )
        msg = response.choices[0].message
        tool_calls = []
        if msg.tool_calls:
            for tc in msg.tool_calls:
                tool_calls.append({
                    "id": tc.id,
                    "name": tc.function.name,
                    "arguments": tc.function.arguments or "",
                })
        assistant = {"role": "assistant", "content": msg.content or ""}
        if tool_calls:
            assistant["tool_calls"] = [
                {"id": tc["id"], "type": "function",
                 "function": {"name": tc["name"], "arguments": tc["arguments"]}}
                for tc in tool_calls
            ]
        self._history.append(assistant)
        return (msg.content, tool_calls)

    def add_tool_results(self, results: list[dict]) -> None:
        """Append tool results to history.
        results: [{"tool_call_id": str, "content": str}]."""
        for r in results:
            self._history.append({"role": "tool", "tool_call_id": r["tool_call_id"], "content": r["content"]})

    def call_once(self, system: str, user_message: str) -> str:
        """
        Single stateless call — does NOT affect history.
        Used for extraction and other one-shot tasks.
        """
        response = self._client.chat.completions.create(
            model=self.model,
            max_tokens=2048,
            temperature=0.1,   # low temp for structured extraction
            messages=[
                {"role": "system", "content": system},
                {"role": "user",   "content": user_message},
            ],
        )
        return response.choices[0].message.content

    # ------------------------------------------------------------------
    # Factory methods for common providers
    # ------------------------------------------------------------------

    @classmethod
    def openrouter(cls, api_key: str, model: str = "google/gemma-4-31b-it", **kwargs) -> "LLMClient":
        return cls(
            api_key=api_key,
            base_url="https://openrouter.ai/api/v1",
            model=model,
            **kwargs,
        )

    @classmethod
    def openai(cls, api_key: str, model: str = "gpt-4o-mini", **kwargs) -> "LLMClient":
        return cls(
            api_key=api_key,
            base_url="https://api.openai.com/v1",
            model=model,
            **kwargs,
        )

    @classmethod
    def groq(cls, api_key: str, model: str = "llama-3.1-8b-instant", **kwargs) -> "LLMClient":
        return cls(
            api_key=api_key,
            base_url="https://api.groq.com/openai/v1",
            model=model,
            **kwargs,
        )


