"""OpenAI-compatible tool calling, plus clearly labeled offline replay."""
import json
import os
from pathlib import Path

from .utils.conversation_log import error_info, safe_endpoint

MAX_OUTPUT_TOKENS = 8192
REASONING_EFFORT = "low"


def completion_usages(metadata):
    """Yield usage per API response so a retry counts as a separate request."""
    if "truncated_attempt" in metadata:
        yield metadata["truncated_attempt"]["usage"]
    yield metadata.get("usage")


class ChatBackend:
    name = "llm"

    def __init__(self, model=None, base_url=None, timeout=300, max_tokens=MAX_OUTPUT_TOKENS):
        from openai import OpenAI
        api_key = os.environ.get("MICROCEARCL_API_KEY") or os.environ.get("OPENAI_API_KEY")
        self.model = model or os.environ.get("MICROCEARCL_MODEL")
        if not api_key or not self.model:
            raise ValueError("配置 MICROCEARCL_MODEL 与 MICROCEARCL_API_KEY（或 OPENAI_API_KEY）后运行 LLM")
        self.client = OpenAI(api_key=api_key,
                             base_url=base_url or os.environ.get("MICROCEARCL_BASE_URL") or None,
                             timeout=timeout, max_retries=2)
        self.max_tokens = min(max_tokens, MAX_OUTPUT_TOKENS)
        self.timeout = timeout
        self.max_retries = 2
        self.endpoint = base_url or os.environ.get("MICROCEARCL_BASE_URL") or str(self.client.base_url)

    def request_parameters(self):
        return {"model": self.model, "tool_choice": "auto", "max_completion_tokens": self.max_tokens,
                "reasoning_effort": REASONING_EFFORT}

    def configuration(self):
        return {"backend": self.name, "model": self.model, "base_url": safe_endpoint(self.endpoint),
                "timeout_seconds": self.timeout, "max_retries": self.max_retries,
                "request_parameters": self.request_parameters()}

    def close(self):
        """Release the HTTP connection pool when a batch ends."""
        self.client.close()

    def complete(self, messages, tools):
        parameters = self.request_parameters()
        if tools is not None:
            parameters["tools"] = tools
        else:
            # Final submission rounds pass None: omit tools and tool_choice.
            parameters.pop("tool_choice", None)
        return self._complete(messages, parameters)

    def json_request_parameters(self):
        parameters = self.request_parameters()
        parameters.pop("tool_choice", None)
        parameters["response_format"] = {"type": "json_object"}
        return parameters

    def complete_json(self, messages):
        """Request the verifier's JSON verdict with the shared model settings."""
        return self._complete(messages, self.json_request_parameters())

    def _complete(self, messages, parameters):
        response = self.client.chat.completions.create(messages=messages, **parameters)
        choice = response.choices[0]
        retry_metadata = {}
        if choice.finish_reason == "length":
            from openai import APIError

            initial_limit = parameters["max_completion_tokens"]
            retry_limit = initial_limit * 2
            try:
                retried_response = self.client.chat.completions.create(
                    messages=messages, **{**parameters, "max_completion_tokens": retry_limit})
            except APIError as exc:
                # Preserve the first response for the caller's truncation handling.
                retry_metadata["truncation_retry_error"] = {
                    "max_completion_tokens": retry_limit, **error_info(exc)}
            else:
                retry_metadata["truncated_attempt"] = {
                    "finish_reason": "length", "max_completion_tokens": initial_limit,
                    "usage": response.usage.model_dump() if response.usage else {}}
                response = retried_response
                choice = response.choices[0]

        message = choice.message.model_dump(exclude_none=True)
        # Keep only documented assistant message fields, never internal reasoning.
        message = {k: v for k, v in message.items() if k in ("role", "content", "tool_calls", "refusal")}
        response_info = {key: getattr(response, key, None) for key in
                         ("id", "model", "created", "system_fingerprint", "service_tier", "_request_id")}
        metadata = {"usage": response.usage.model_dump() if response.usage else {},
                    "finish_reason": choice.finish_reason,
                    "response_info": {k: v for k, v in response_info.items() if v is not None},
                    **retry_metadata}
        return message, metadata


class ReplayBackend:
    """Recorded assistant messages. This verifies plumbing, not LLM accuracy."""
    name = "replay"
    model = "offline-replay"

    def __init__(self, path):
        self.path = str(path)
        self.turns = iter(json.loads(Path(path).read_text(encoding="utf-8"))["turns"])

    def request_parameters(self):
        return {"model": self.model}

    def configuration(self):
        return {"backend": self.name, "model": self.model, "replay_file": self.path,
                "request_parameters": self.request_parameters()}

    def close(self):
        pass

    def complete(self, messages, tools):
        try:
            message = next(self.turns)
        except StopIteration as exc:
            raise RuntimeError("回放耗尽，尚未完成诊断") from exc
        return message, {"usage": {}, "finish_reason": "replay"}
