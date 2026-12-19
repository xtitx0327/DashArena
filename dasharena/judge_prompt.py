from __future__ import annotations

import json
import re
import base64
import io
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from dasharena.io_utils import image_part, read_json
JUDGE_SYSTEM = '''You are judging two dashboards for the same analytical task.
Prefer the dashboard that better supports the analytical intent, uses the data coherently, provides useful interactions, and has clearer visual design. Judge the resulting analytical experience, not compliance with any implementation framework, chart library, file structure, viewport convention, localhost endpoint, or testing attribute. The task is an open-ended analytical objective rather than a mandatory component checklist. Different chart choices, layouts, and interaction designs are valid when they support the intent well. Do not reward extra tabs, chart count, information density, or visual complexity by itself. Before claiming that an analytical goal is missing, inspect all screenshots for a semantically equivalent view implemented with a different visual form.

Treat trajectory execution reports as hard evidence for interaction usability. Also judge whether the trajectory covers important pages/tabs, exercises meaningful controls and chart interactions, and represents a useful analytical walkthrough rather than a shallow click script. In the reports, status=error means the action could not be executed. changed_chart_ids, changed_text_component_ids, and changed_control_ids list the specific components whose state changed after the action. Component ids are opaque stable identifiers: do not infer superficial, synthetic, or weaker behavior from their naming style. Control-only changes must not be described as successful view updates. If an action expected a visual update but changed_chart_ids and changed_text_component_ids are both empty, treat that interaction as weak or failed. The screenshots are page/tab screenshots captured from the initial view and from trajectory steps marked is_switch_tab=true, not every interaction step.

Candidates can be rendered from different valid samples of the same source data. Do not infer an error merely because exact KPI values differ across candidates. Evaluate whether each candidate is internally coherent with the provided fields and analytical task.

Return strict JSON with keys: preference, reason, a_strengths, a_weaknesses, b_strengths, b_weaknesses. preference must be one of: A is better, B is better, it's a tie, both are good, both are bad.'''


def screenshot_key(path: Path) -> str:
	name = path.name
	if name == 'initial.png':
		return name
	if name.startswith('page_'):
		parts = name.split('_', 2)
		if len(parts) == 3:
			return parts[2]
	return name


def screenshot_paths(screenshot_dir: Path) -> list[Path]:
	paths = []
	initial = screenshot_dir / 'initial.png'
	if initial.exists():
		paths.append(initial)
	paths += sorted(screenshot_dir.glob('page_*.png'))
	seen: set[str] = set()
	deduped: list[Path] = []
	for path in paths:
		key = screenshot_key(path)
		if key in seen:
			continue
		seen.add(key)
		deduped.append(path)
	return deduped


def screenshot_parts(label: str, screenshot_dir: Path) -> list[dict[str, Any]]:
	parts: list[dict[str, Any]] = [{'type': 'text', 'text': f'{label} page/tab screenshots'}]
	paths = screenshot_paths(screenshot_dir)
	if len(paths) <= 20:
		for path in paths:
			parts.append({'type': 'text', 'text': f'{label}: {path.name}'})
			parts.append(image_part(path))
		return parts
	for index in range(0, len(paths), 2):
		group = paths[index:index + 2]
		images = []
		for path in group:
			with Image.open(path) as source:
				image = source.convert('RGB')
				image.thumbnail((1600, 850))
				images.append(ImageOps.pad(image, (1600, 850), color = 'white'))
		sheet = Image.new('RGB', (1600, 850 * len(images)), 'white')
		for row, image in enumerate(images):
			sheet.paste(image, (0, row * 850))
		buffer = io.BytesIO()
		sheet.save(buffer, format = 'JPEG', quality = 88)
		data = base64.b64encode(buffer.getvalue()).decode('ascii')
		parts.append({'type': 'text', 'text': f'{label}: ' + ', '.join(path.name for path in group)})
		parts.append({'type': 'image_url', 'image_url': {'url': f'data:image/jpeg;base64,{data}'}})
	return parts


def compact_task_text(text: str) -> str:
	if not text.startswith(('Dashboard generation task:\n', 'Dashboard evaluation task:\n')):
		return text
	text = re.sub(r'\n## Task\n.*?(?=\n## Analytical Goals\n|\Z)', '', text, flags = re.S)
	text = text.replace('## Analytical Goals', '## Non-Exhaustive Analytical Goals')
	text = text.replace('## Interaction Expectation', '## Desired Interaction Capabilities')
	pattern = r'\n## Data Access\n.*?(?=\n## Implementation Constraints\n|\Z)'
	text = re.sub(pattern, '', text, flags = re.S)
	return re.sub(r'\n## Implementation Constraints\n.*?\Z', '', text, flags = re.S).rstrip()


def evaluation_task_text(task: dict[str, Any]) -> str:
	lines = [
		'Dashboard evaluation task:',
		f'# {task.get("title", "Dashboard task")}',
		'',
		'## User Context',
		task.get('user_context', ''),
		'',
		'## Non-Exhaustive Analytical Goals'
	]
	lines += [f'- {item}' for item in task.get('analytical_goals', [])]
	lines += ['', '## Desired Interaction Capabilities', task.get('interaction_expectation', ''), '', '## Dataset Fields']
	for table in task.get('data_access', {}).get('tables', []):
		fields = ', '.join(str(field.get('name', '')) for field in table.get('fields', []))
		lines.append(f'- {table.get("file", "table")}: {fields}')
	return '\n'.join(lines)


def short_text(value: Any, limit: int = 220) -> str:
	text = str(value or '').replace('\n', ' ').strip()
	return text if len(text) <= limit else text[:limit - 3] + '...'


def short_list(values: Any, limit: int = 20) -> list[str]:
	if not isinstance(values, list):
		return []
	items = [str(value) for value in values[:limit]]
	if len(values) > limit:
		items.append(f'... +{len(values) - limit} more')
	return items


def summarize_trajectory_report(report: dict[str, Any]) -> dict[str, Any]:
	steps = report.get('steps', [])
	summary_steps = []
	for step in steps:
		if not isinstance(step, dict):
			continue
		summary_steps.append({
			'index': step.get('index'),
			'type': step.get('type'),
			'target': step.get('target'),
			'status': step.get('status'),
			'intent': short_text(step.get('intent')),
			'expected_change': short_text(step.get('expected_change')),
			'changed_chart_ids': short_list(step.get('changed_chart_ids')),
			'changed_text_component_ids': short_list(step.get('changed_text_component_ids')),
			'changed_control_ids': short_list(step.get('changed_control_ids')),
			'error': short_text(step.get('error'), 260)
		})
	statuses = Counter(str(step.get('status')) for step in steps if isinstance(step, dict))
	renderability_checks = report.get('renderability_checks') or {
		key: value for key, value in report.get('executable_checks', {}).items() if key != 'trajectory_valid'
	}
	replayability_checks = report.get('replayability_checks') or {
		'trajectory_valid': report.get('executable_checks', {}).get('trajectory_valid'),
		**report.get('usability_checks', {})
	}
	return {
		'url': report.get('url'),
		'renderable': report.get('renderable', all(renderability_checks.values())),
		'replayable': report.get('replayable', bool(report.get('usable'))),
		'renderability_checks': renderability_checks,
		'replayability_checks': replayability_checks,
		'num_steps': len(steps),
		'status_counts': dict(statuses),
		'steps': summary_steps
	}


def trajectory_report_text(label: str, report: dict[str, Any], trajectory_mode: str) -> str:
	payload = summarize_trajectory_report(report) if trajectory_mode == 'summary' else report
	return f'{label} trajectory report:\n' + json.dumps(payload, ensure_ascii = False, indent = 2)


def compact_trajectory_text(text: str) -> str:
	prefixes = ['A trajectory report:\n', 'B trajectory report:\n']
	prefix = next((item for item in prefixes if text.startswith(item)), None)
	if prefix is None:
		return text
	try:
		report = json.loads(text[len(prefix):])
	except Exception:
		return text
	return prefix + json.dumps(summarize_trajectory_report(report), ensure_ascii = False, indent = 2)


def task_text(task: dict[str, Any], text_mode: str) -> str:
	return evaluation_task_text(task)


def build_judge_messages(
	task: dict[str, Any],
	schema: dict[str, Any],
	a_dir: Path,
	b_dir: Path,
	text_mode: str = 'compact',
	trajectory_mode: str = 'summary'
) -> list[dict[str, Any]]:
	content: list[dict[str, Any]] = [({'type': 'text', 'text': task_text(task, text_mode)})]
	if text_mode not in {'no_schema', 'compact'}:
		content.append({'type': 'text', 'text': 'Dataset schema:\n' + json.dumps(schema, ensure_ascii = False, indent = 2)})
	content += [
		{'type': 'text', 'text': trajectory_report_text('A', read_json(a_dir / 'trajectory_report.json'), trajectory_mode)},
		{'type': 'text', 'text': trajectory_report_text('B', read_json(b_dir / 'trajectory_report.json'), trajectory_mode)}
	]
	content += screenshot_parts('A', a_dir)
	content += screenshot_parts('B', b_dir)
	return [{'role': 'system', 'content': JUDGE_SYSTEM}, {'role': 'user', 'content': content}]
