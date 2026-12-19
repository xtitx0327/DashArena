from __future__ import annotations

from pathlib import Path
from typing import Any

import openai

from dasharena.io_utils import extract_json, write_json
from dasharena.judge_prompt import build_judge_messages
from dasharena.llm_logging import RetryableLLMError, chat_completion, finish_reasons, response_usage, response_was_truncated


def judge_pair(
	client: openai.OpenAI,
	task: dict[str, Any],
	schema: dict[str, Any],
	a_dir: Path,
	b_dir: Path,
	out_path: Path,
	model: str = 'claude-opus-4-6',
	max_tokens: int = 16000,
	log_path: Path | None = None,
	trace_path: Path | None = None,
	text_mode: str = 'compact',
	trajectory_mode: str = 'summary'
) -> dict[str, Any]:
	messages = build_judge_messages(task, schema, a_dir, b_dir, text_mode = text_mode, trajectory_mode = trajectory_mode)
	response = chat_completion(client, log_path, 'vlm_judge_pair', model, messages, max_tokens)
	output = response.choices[0].message.content or ''
	if trace_path is not None:
		write_json(trace_path, {
			'model': model,
			'prompt_config': {'text_mode': text_mode, 'trajectory_mode': trajectory_mode},
			'messages': messages,
			'output': output,
			'finish_reasons': finish_reasons(response),
			'usage': response_usage(response)
		})
	if response_was_truncated(response):
		raise RetryableLLMError('Judge output was truncated by the completion token limit')
	result = extract_json(output)
	write_json(out_path, result)
	return result
