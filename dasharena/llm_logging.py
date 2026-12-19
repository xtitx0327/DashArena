from __future__ import annotations

import json
import time
from threading import Lock
from pathlib import Path
from typing import Any

import openai


LOG_LOCK = Lock()


class RetryableLLMError(RuntimeError):
	pass


class NonRetryableLLMError(RuntimeError):
	pass


def field_value(obj: Any, key: str, default: Any = None) -> Any:
	if obj is None:
		return default
	if isinstance(obj, dict):
		return obj.get(key, default)
	return getattr(obj, key, default)


def usage_int(obj: Any, key: str) -> int:
	return int(field_value(obj, key, 0) or 0)


def response_usage(response: Any) -> dict[str, int]:
	usage = getattr(response, 'usage', None)
	details = field_value(usage, 'prompt_tokens_details')
	return {
		'prompt_tokens': usage_int(usage, 'prompt_tokens'),
		'completion_tokens': usage_int(usage, 'completion_tokens'),
		'cached_tokens': usage_int(details, 'cached_tokens')
	}


def finish_reasons(response: Any) -> list[str | None]:
	return [field_value(choice, 'finish_reason') for choice in field_value(response, 'choices', []) or []]


def response_was_truncated(response: Any) -> bool:
	return any(reason == 'length' for reason in finish_reasons(response))


def is_retryable_exception(exc: Exception) -> bool:
	if isinstance(exc, RetryableLLMError):
		return True
	if isinstance(exc, NonRetryableLLMError):
		return False
	name = exc.__class__.__name__
	if name in {'APIConnectionError', 'APITimeoutError', 'RateLimitError', 'InternalServerError'}:
		return True
	status_code = getattr(exc, 'status_code', None)
	if status_code in {408, 409, 429, 500, 502, 503, 504}:
		return True
	text = str(exc).lower()
	return any(fragment in text for fragment in ['timed out', 'timeout', 'connection reset', 'temporarily unavailable', 'insufficient balance', 'account balance'])


def append_call_log(path: Path | None, record: dict[str, Any]) -> None:
	if path is None:
		return
	with LOG_LOCK:
		path.parent.mkdir(parents = True, exist_ok = True)
		items = json.loads(path.read_text(encoding = 'utf-8')) if path.exists() else []
		items.append(record)
		path.write_text(json.dumps(items, ensure_ascii = False, indent = 2), encoding = 'utf-8')


def chat_completion(
	client: openai.OpenAI,
	log_path: Path | None,
	stage: str,
	model: str,
	messages: list[dict[str, Any]],
	max_tokens: int
) -> Any:
	start = time.perf_counter()
	try:
		response = client.chat.completions.create(
			model = model,
			messages = messages,
			max_completion_tokens = max_tokens
		)
	except Exception as exc:
		if 'max_completion_tokens' not in str(exc):
			raise
		response = client.chat.completions.create(
			model = model,
			messages = messages,
			max_tokens = max_tokens
		)
	append_call_log(log_path, {
		'stage': stage,
		'model': model,
		'max_completion_tokens_requested': max_tokens,
		'elapsed_seconds': round(time.perf_counter() - start, 3),
		'finish_reasons': finish_reasons(response),
		'usage': response_usage(response)
	})
	return response
