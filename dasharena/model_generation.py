from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import openai

from dasharena.io_utils import data_test_ids, extract_html, extract_json, html_is_complete, write_json
from dasharena.llm_logging import NonRetryableLLMError, RetryableLLMError, chat_completion, response_was_truncated
from dasharena.task_prompt import build_generation_task, generation_task_text
from dasharena.trajectory_schema import load_schema, validate_trajectory


DASHBOARD_MAX_COMPLETION_TOKENS = 128000
TRAJECTORY_MAX_COMPLETION_TOKENS = 32000


def html_messages_from_task(task: dict[str, Any]) -> list[dict[str, Any]]:
	system = '''You generate a complete web-based analytical dashboard as a single HTML file.
Use ECharts as the charting library. The dashboard must fit a 1440x900 landscape viewport without vertical scrolling, though multiple tabs/pages are allowed. Fetch data from the provided localhost endpoints instead of embedding the dataset. Compute all displayed metrics from the fetched CSV data; do not hard-code KPI values, chart data, or filter option values. Add stable data-test-id attributes to every chart, tab, filter, button, and other interactive control. Return only the complete HTML document.'''
	user = {
		'role': 'user',
		'content': generation_task_text(task) + '\n\nBuild the dashboard now. Do not include explanations or markdown fences.'
	}
	return [{'role': 'system', 'content': system}, user]


def html_messages(seed: dict[str, Any], schema: dict[str, Any]) -> list[dict[str, Any]]:
	return html_messages_from_task(build_generation_task(seed, schema))


def trajectory_messages(
	base_messages: list[dict[str, Any]],
	html: str,
	targets: list[str]
) -> list[dict[str, Any]]:
	schema = load_schema()
	user = {
		'role': 'user',
		'content': 'Now generate an interaction trajectory for the dashboard you just wrote.\n'
		+ 'Use only the following JSON schema:\n'
		+ json.dumps(schema, ensure_ascii = False, indent = 2)
		+ '\n\nAvailable data-test-id targets:\n'
		+ json.dumps(targets, ensure_ascii = False, indent = 2)
		+ '\n\nReturn strict JSON only. Use 5 to 10 meaningful actions. Each step should describe the analytical intent and the expected visual change. Use only targets that exist in the HTML. The target field must be the bare data-test-id value from the list, for example tab-overview, not a CSS selector such as [data-test-id="tab-overview"]. For control.set, use values that are actually valid for the control in the HTML, such as an existing option value or visible option label. Use dom.click for arbitrary clickable DOM elements such as tabs, navigation items, buttons, cards, or disclosure controls. If a dom.click action switches to a different page/tab/view, set is_switch_tab to true so the evaluator can capture that page. Include page/tab switching actions early, before analytical filters when possible. Do not revise the HTML.'
	}
	return base_messages + [{'role': 'assistant', 'content': html}, user]


def generate_candidate(
	client: openai.OpenAI,
	seed: dict[str, Any],
	schema: dict[str, Any],
	out_dir: Path,
	model: str = 'claude-sonnet-4-5',
	max_tokens: int = DASHBOARD_MAX_COMPLETION_TOKENS,
	log_path: Path | None = None,
	stage_prefix: str = 'candidate'
) -> dict[str, Any]:
	out_dir.mkdir(parents = True, exist_ok = True)
	messages = html_messages(seed, schema)
	html_response = chat_completion(client, log_path, f'{stage_prefix}_html_generation', model, messages, max_tokens)
	html = extract_html(html_response.choices[0].message.content or '')
	if not html_is_complete(html):
		(out_dir / 'index.incomplete.html').write_text(html, encoding = 'utf-8')
		if response_was_truncated(html_response):
			raise RetryableLLMError('HTML generation was truncated by the completion token limit')
		raise NonRetryableLLMError('HTML generation returned an incomplete document')
	(out_dir / 'index.html').write_text(html, encoding = 'utf-8')

	targets = data_test_ids(html)
	write_json(out_dir / 'data_test_ids.json', targets)

	trajectory_response = chat_completion(client, log_path, f'{stage_prefix}_trajectory_generation', model, trajectory_messages(messages, html, targets), min(max_tokens, TRAJECTORY_MAX_COMPLETION_TOKENS))
	if response_was_truncated(trajectory_response):
		raise RetryableLLMError('Trajectory generation was truncated by the completion token limit')
	try:
		trajectory = extract_json(trajectory_response.choices[0].message.content or '')
		validate_trajectory(trajectory)
	except Exception as exc:
		raise NonRetryableLLMError(f'Trajectory generation returned invalid JSON/schema: {exc}') from exc
	write_json(out_dir / 'trajectory.json', trajectory)

	return {'html_path': str(out_dir / 'index.html'), 'trajectory_path': str(out_dir / 'trajectory.json'), 'data_test_ids': targets}


def generate_trajectory_for_html(
	client: openai.OpenAI,
	task: dict[str, Any],
	html: str,
	out_dir: Path,
	model: str = 'claude-sonnet-4-5',
	max_tokens: int = TRAJECTORY_MAX_COMPLETION_TOKENS,
	log_path: Path | None = None,
	stage: str = 'trajectory_regeneration'
) -> dict[str, Any]:
	"""Regenerate trajectory for an existing HTML file during ablation/debug runs."""
	targets = data_test_ids(html)
	write_json(out_dir / 'data_test_ids.json', targets)
	messages = html_messages_from_task(task)
	response = chat_completion(client, log_path, stage, model, trajectory_messages(messages, html, targets), max_tokens)
	if response_was_truncated(response):
		raise RetryableLLMError('Trajectory generation was truncated by the completion token limit')
	try:
		trajectory = extract_json(response.choices[0].message.content or '')
		validate_trajectory(trajectory)
	except Exception as exc:
		raise NonRetryableLLMError(f'Trajectory generation returned invalid JSON/schema: {exc}') from exc
	write_json(out_dir / 'trajectory.json', trajectory)
	return trajectory
