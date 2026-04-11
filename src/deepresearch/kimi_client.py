from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from openai import OpenAI

from .env import load_dotenv


DEFAULT_MODEL = "kimi-k2.5"
DEFAULT_BASE_URL = "https://api.moonshot.cn/v1"
KIMI_CODE_BASE_URL = "https://api.kimi.com/coding/v1"
KIMI_CODE_MODEL = "kimi-for-coding"
KIMI_CODE_MAX_CONTEXT_SIZE = 128000
KIMI_CODE_TEXT_TIMEOUT_SECONDS = 600
KIMI_CODE_JSON_TIMEOUT_SECONDS = 600
KIMI_CODE_WEB_TIMEOUT_SECONDS = 600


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


@dataclass
class ResolvedRuntimeConfig:
    api_key: str | None
    api_key_source: str
    api_key_kind: str
    model: str
    base_url: str
    backend: str
    compatibility: str
    recommendation: str


def resolve_api_key(api_key: str | None = None) -> str | None:
    load_dotenv()
    return api_key or os.getenv("MOONSHOT_API_KEY") or os.getenv("KIMI_API_KEY")


def resolve_model(model: str | None = None) -> str:
    load_dotenv()
    return model or os.getenv("KIMI_MODEL") or os.getenv("MOONSHOT_MODEL") or DEFAULT_MODEL


def resolve_base_url(base_url: str | None = None) -> str:
    load_dotenv()
    return base_url or os.getenv("KIMI_BASE_URL") or os.getenv("MOONSHOT_BASE_URL") or DEFAULT_BASE_URL


def detect_api_key_source(api_key: str | None = None) -> str:
    if api_key:
        return "explicit-argument"
    load_dotenv()
    if os.getenv("MOONSHOT_API_KEY"):
        return "MOONSHOT_API_KEY"
    if os.getenv("KIMI_API_KEY"):
        return "KIMI_API_KEY"
    return "missing"


def detect_api_key_kind(api_key: str | None) -> str:
    normalized = (api_key or "").strip()
    if not normalized:
        return "missing"
    if normalized.startswith("sk-kimi-"):
        return "kimi-code"
    if normalized.startswith("sk-"):
        return "moonshot-open-platform"
    return "unknown"


def find_kimi_code_command() -> str | None:
    candidates = [
        shutil.which("kimi-code"),
        shutil.which("kimi-code.exe"),
        str(Path.home() / ".local" / "bin" / "kimi-code.exe"),
        str(Path.home() / ".local" / "bin" / "kimi-code"),
    ]
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return candidate
    return None


def resolve_runtime_config(
    *,
    api_key: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
) -> ResolvedRuntimeConfig:
    resolved_key = resolve_api_key(api_key)
    key_source = detect_api_key_source(api_key)
    key_kind = detect_api_key_kind(resolved_key)

    compatibility = "ok"
    recommendation = ""
    backend = "openai-direct"

    if key_kind == "missing":
        return ResolvedRuntimeConfig(
            api_key=resolved_key,
            api_key_source=key_source,
            api_key_kind=key_kind,
            model=resolve_model(model),
            base_url=resolve_base_url(base_url),
            backend=backend,
            compatibility="missing-key",
            recommendation="Set MOONSHOT_API_KEY or KIMI_API_KEY in .env before running the project.",
        )

    if key_kind == "kimi-code":
        backend = "kimi-code-cli"
        resolved_model = model or os.getenv("KIMI_MODEL") or KIMI_CODE_MODEL
        resolved_base_url = base_url or os.getenv("KIMI_BASE_URL") or KIMI_CODE_BASE_URL
        if not find_kimi_code_command():
            compatibility = "missing-kimi-cli"
            recommendation = (
                "Detected a Kimi Code key. This repo now routes sk-kimi keys through the official "
                "Kimi CLI, but `kimi-code` is not installed. Install it from https://code.kimi.com/ "
                "and try again."
            )
        else:
            compatibility = "auto-routed"
            recommendation = (
                "Detected a Kimi Code key and automatically switched this run to the official Kimi CLI "
                f"backend using {resolved_base_url} with model {resolved_model}."
            )
        return ResolvedRuntimeConfig(
            api_key=resolved_key,
            api_key_source=key_source,
            api_key_kind=key_kind,
            model=resolved_model,
            base_url=resolved_base_url,
            backend=backend,
            compatibility=compatibility,
            recommendation=recommendation,
        )

    resolved_model = resolve_model(model)
    resolved_base_url = resolve_base_url(base_url)
    if "api.kimi.com/coding" in resolved_base_url.lower():
        compatibility = "likely-misconfigured"
        recommendation = (
            "Detected a standard API key, but the base_url points at the Kimi Code endpoint. "
            f"Switch back to {DEFAULT_BASE_URL} with model {DEFAULT_MODEL}."
        )

    return ResolvedRuntimeConfig(
        api_key=resolved_key,
        api_key_source=key_source,
        api_key_kind=key_kind,
        model=resolved_model,
        base_url=resolved_base_url,
        backend=backend,
        compatibility=compatibility,
        recommendation=recommendation,
    )


def validate_runtime_config(
    *,
    api_key: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
) -> ResolvedRuntimeConfig:
    config = resolve_runtime_config(api_key=api_key, model=model, base_url=base_url)
    if config.compatibility == "missing-key":
        raise RuntimeError(
            "Missing MOONSHOT_API_KEY or KIMI_API_KEY. "
            "Create a .env file in the project root and try again."
        )
    if config.compatibility == "missing-kimi-cli":
        raise RuntimeError(config.recommendation)
    if config.compatibility == "likely-misconfigured":
        raise RuntimeError(config.recommendation)
    return config


def explain_api_error(exc: Exception, *, model: str | None = None, base_url: str | None = None) -> str:
    runtime = resolve_runtime_config(model=model, base_url=base_url)
    lines = [
        "Kimi request failed.",
        f"Active backend: {runtime.backend}",
        f"Active config: model={runtime.model}, base_url={runtime.base_url}",
        f"API key source: {runtime.api_key_source} (key_kind={runtime.api_key_kind}, compatibility={runtime.compatibility})",
    ]
    if runtime.recommendation:
        lines.extend(["", runtime.recommendation])
    lines.extend(["", f"Server message: {exc}"])
    return "\n".join(lines)


class _DirectOpenAIClient:
    def __init__(self, runtime: ResolvedRuntimeConfig) -> None:
        self.model = runtime.model
        self.base_url = runtime.base_url
        self.client = OpenAI(api_key=runtime.api_key, base_url=self.base_url)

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


class _KimiCodeCliClient:
    def __init__(self, runtime: ResolvedRuntimeConfig) -> None:
        command = find_kimi_code_command()
        if not command:
            raise RuntimeError(
                "Detected a Kimi Code key, but `kimi-code` is not installed. "
                "Install it from https://code.kimi.com/ and try again."
            )
        self.command = command
        self.runtime = runtime

    def _config_json(self) -> str:
        return json.dumps(
            {
                "default_model": "kimi-code",
                "models": {
                    "kimi-code": {
                        "provider": "kimi",
                        "model": self.runtime.model,
                        "max_context_size": KIMI_CODE_MAX_CONTEXT_SIZE,
                    }
                },
                "providers": {
                    "kimi": {
                        "type": "kimi",
                        "base_url": self.runtime.base_url,
                        "api_key": "placeholder",
                    }
                },
            },
            ensure_ascii=False,
        )

    def _resolve_timeout_seconds(self, default_seconds: int, env_name: str) -> float:
        raw_value = os.getenv(env_name)
        if raw_value is None or not raw_value.strip():
            return float(default_seconds)
        try:
            parsed = float(raw_value)
        except ValueError as exc:
            raise RuntimeError(f"Invalid {env_name}: {raw_value!r}. Expected a number of seconds.") from exc
        if parsed <= 0:
            raise RuntimeError(f"Invalid {env_name}: {raw_value!r}. Expected a positive number of seconds.")
        return parsed

    def _run_prompt(self, prompt: str, *, timeout_seconds: float) -> str:
        env = os.environ.copy()
        env["KIMI_API_KEY"] = self.runtime.api_key or ""
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        command_dir = str(Path(self.command).parent)
        env["Path"] = command_dir + os.pathsep + env.get("Path", "")

        try:
            completed = subprocess.run(
                [
                    self.command,
                    "--print",
                    "--final-message-only",
                    "--prompt",
                    prompt,
                    "--config",
                    self._config_json(),
                ],
                cwd=Path.cwd(),
                env=env,
                text=True,
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_seconds,
            )
        except subprocess.TimeoutExpired as exc:
            partial_output = "\n".join(
                part.strip()
                for part in [exc.stdout or "", exc.stderr or ""]
                if isinstance(part, str) and part.strip()
            ).strip()
            message = f"kimi-code timed out after {timeout_seconds:.0f}s."
            if partial_output:
                message = f"{message}\n\nPartial output:\n{partial_output}"
            raise RuntimeError(message) from exc

        combined_output = "\n".join(
            part.strip() for part in [completed.stdout, completed.stderr] if part and part.strip()
        ).strip()
        cleaned_lines = [
            line
            for line in combined_output.splitlines()
            if not line.startswith("To resume this session:")
        ]
        cleaned_output = "\n".join(cleaned_lines).strip()

        if completed.returncode != 0:
            raise RuntimeError(cleaned_output or f"kimi-code exited with code {completed.returncode}")
        return cleaned_output

    def text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 4096,
        temperature: float | None = None,
    ) -> str:
        del max_tokens, temperature
        prompt = (
            f"{system_prompt}\n\n"
            "Respond to the user directly. "
            "Do not explain your internal process.\n\n"
            f"{user_prompt}"
        )
        return self._run_prompt(
            prompt,
            timeout_seconds=self._resolve_timeout_seconds(
                KIMI_CODE_TEXT_TIMEOUT_SECONDS,
                "KIMI_CLI_TEXT_TIMEOUT_SECONDS",
            ),
        )

    def json_object(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 2048,
    ) -> dict[str, Any]:
        del max_tokens
        prompt = (
            f"{system_prompt}\n\n"
            "Return only a JSON object. Do not wrap it in markdown. "
            "Do not add any prose before or after the JSON.\n\n"
            f"{user_prompt}"
        )
        output = self._run_prompt(
            prompt,
            timeout_seconds=self._resolve_timeout_seconds(
                KIMI_CODE_JSON_TIMEOUT_SECONDS,
                "KIMI_CLI_JSON_TIMEOUT_SECONDS",
            ),
        )
        try:
            return json.loads(output)
        except json.JSONDecodeError:
            start = output.find("{")
            end = output.rfind("}")
            if start == -1 or end == -1 or end < start:
                raise RuntimeError(f"Expected JSON output from kimi-code, got: {output}") from None
            return json.loads(output[start : end + 1])

    def web_research(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 8192,
    ) -> ChatResult:
        del max_tokens
        prompt = (
            f"{system_prompt}\n\n"
            "Use web browsing whenever current information matters. "
            "Return the final answer directly for the user.\n\n"
            f"{user_prompt}"
        )
        return ChatResult(
            content=self._run_prompt(
                prompt,
                timeout_seconds=self._resolve_timeout_seconds(
                    KIMI_CODE_WEB_TIMEOUT_SECONDS,
                    "KIMI_CLI_WEB_TIMEOUT_SECONDS",
                ),
            ),
            usage={},
            trace=[{"backend": "kimi-code-cli"}],
        )


class KimiClient:
    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
    ) -> None:
        runtime = validate_runtime_config(api_key=api_key, model=model, base_url=base_url)
        self.runtime = runtime
        self.model = runtime.model
        self.base_url = runtime.base_url
        if runtime.backend == "kimi-code-cli":
            self._backend = _KimiCodeCliClient(runtime)
        else:
            self._backend = _DirectOpenAIClient(runtime)

    def text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 4096,
        temperature: float | None = None,
    ) -> str:
        return self._backend.text(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_tokens=max_tokens,
            temperature=temperature,
        )

    def json_object(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 2048,
    ) -> dict[str, Any]:
        return self._backend.json_object(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_tokens=max_tokens,
        )

    def web_research(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 8192,
    ) -> ChatResult:
        return self._backend.web_research(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_tokens=max_tokens,
        )
