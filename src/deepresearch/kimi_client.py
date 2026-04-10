from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any

from openai import OpenAI

from .env import load_dotenv


WEB_SEARCH_TOOL = [
    {
        "type": "builtin_function",
        "function": {
            "name": "$web_search",
        },
    }
]


@dataclass
class ChatResult:
    content: str
    usage: dict[str, Any]
    trace: list[dict[str, Any]]


class KimiClient:
    def __init__(
        self,
        api_key: str | None = None,
        model: str = "kimi-k2.5",
        base_url: str = "https://api.moonshot.cn/v1",
    ) -> None:
        load_dotenv()
        resolved_key = api_key or os.getenv("MOONSHOT_API_KEY") or os.getenv("KIMI_API_KEY")
        if not resolved_key:
            raise RuntimeError(
                "Missing MOONSHOT_API_KEY or KIMI_API_KEY. "
                "Set it in cmd with: set MOONSHOT_API_KEY=your-key, "
                "or create a .env file in the project root."
            )
        self.model = model
        self.base_url = base_url
        self.client = OpenAI(api_key=resolved_key, base_url=base_url)

    def _supports_fixed_sampling(self) -> bool:
        return self.model.startswith("kimi-k2.5")

    def _create_completion(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        thinking_disabled: bool = False,
        max_tokens: int = 8192,
        temperature: float | None = None,
        response_format: dict[str, Any] | None = None,
    ):
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
        }
        if tools is not None:
            kwargs["tools"] = tools
        if response_format is not None:
            kwargs["response_format"] = response_format
        if thinking_disabled:
            kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
        if temperature is not None and not self._supports_fixed_sampling():
            kwargs["temperature"] = temperature
        return self.client.chat.completions.create(**kwargs)

    def text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 4096,
        temperature: float | None = None,
    ) -> str:
        completion = self._create_completion(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return completion.choices[0].message.content or ""

    def json_object(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 2048,
    ) -> dict[str, Any]:
        completion = self._create_completion(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
        )
        return json.loads(completion.choices[0].message.content or "{}")

    def web_research(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 8192,
    ) -> ChatResult:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        trace: list[dict[str, Any]] = []

        while True:
            completion = self._create_completion(
                messages=messages,
                tools=WEB_SEARCH_TOOL,
                thinking_disabled=True,
                max_tokens=max_tokens,
            )
            choice = completion.choices[0]
            message = choice.message

            trace.append(
                {
                    "finish_reason": choice.finish_reason,
                    "content": message.content,
                    "tool_calls": [
                        {
                            "id": tool_call.id,
                            "name": tool_call.function.name,
                            "arguments": tool_call.function.arguments,
                        }
                        for tool_call in (message.tool_calls or [])
                    ],
                }
            )

            if choice.finish_reason != "tool_calls":
                return ChatResult(
                    content=message.content or "",
                    usage={
                        "prompt_tokens": getattr(completion.usage, "prompt_tokens", None),
                        "completion_tokens": getattr(completion.usage, "completion_tokens", None),
                        "total_tokens": getattr(completion.usage, "total_tokens", None),
                    },
                    trace=trace,
                )

            messages.append(
                {
                    "role": "assistant",
                    "content": message.content,
                    "tool_calls": [
                        {
                            "id": tool_call.id,
                            "type": tool_call.type,
                            "function": {
                                "name": tool_call.function.name,
                                "arguments": tool_call.function.arguments,
                            },
                        }
                        for tool_call in message.tool_calls
                    ],
                }
            )

            for tool_call in message.tool_calls:
                payload = tool_call.function.arguments
                if not isinstance(payload, str):
                    payload = json.dumps(payload, ensure_ascii=False)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "name": tool_call.function.name,
                        "content": payload,
                    }
                )
