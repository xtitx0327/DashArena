from __future__ import annotations

from typing import Any


def compact_schema(schema: dict[str, Any]) -> dict[str, Any]:
	tables = []
	for table in schema.get('tables', []):
		tables.append({
			'file': table.get('file'),
			'endpoint': table.get('endpoint'),
			'rows': table.get('rows'),
			'bytes': table.get('bytes'),
			'fields': table.get('fields', [])
		})
	return {'tables': tables}


def sentence(text: str) -> str:
	return text.strip().rstrip('.')


def cell(text: Any) -> str:
	return str(text).replace('\n', ' ').replace('|', '\\|')


def build_generation_task(seed: dict[str, Any], schema: dict[str, Any]) -> dict[str, Any]:
	user_context = sentence(seed['user_context'])
	task = sentence(seed['task'])
	return {
		'title': seed.get('title', 'Dashboard generation task'),
		'user_context': user_context,
		'task': task,
		'analytical_goals': seed['analytical_goals'],
		'interaction_expectation': seed['interaction_expectation'],
		'data_access': {
			'instruction': 'Fetch the CSV data from the listed localhost endpoints at runtime. Do not embed the full dataset in the HTML. Field example values are valid examples to help build filters and interactions; they are not exhaustive and must not be hard-coded as metric results. Compute all displayed metrics from the loaded CSV data.',
			'tables': compact_schema(schema)['tables']
		},
		'implementation_constraints': [
			'Return one complete HTML document.',
			'Use ECharts as the charting library.',
			'The dashboard must fit a 1440x900 landscape viewport without vertical scrolling.',
			'Multiple tabs or pages are allowed if they improve organization.',
			'Expose stable data-test-id attributes on every chart, tab, filter, button, and other interactive control.',
			'Prefer useful analytical coverage over pixel-level reproduction of any reference dashboard.'
		]
	}


def data_access_text(data_access: dict[str, Any]) -> list[str]:
	lines = [data_access.get('instruction', '')]
	for table in data_access.get('tables', []):
		lines += [
			'',
			f'### {table.get("file", "table")}',
			f'- Endpoint: `{table.get("endpoint", "")}`',
			f'- Rows: {table.get("rows", "")}',
			f'- Size: {table.get("bytes", "")} bytes',
			'',
			'| Field | Type | Non-null Rows | Example Values |',
			'| --- | --- | --- | --- |'
		]
		for field in table.get('fields', []):
			examples = ', '.join(f'`{cell(item)}`' for item in field.get('examples', []))
			lines.append(f'| `{cell(field.get("name", ""))}` | `{cell(field.get("dtype", ""))}` | {field.get("non_null", "")} | {examples} |')
	return lines


def generation_task_text(task: dict[str, Any]) -> str:
	lines = [
		f'# {task["title"]}',
		'',
		'## User Context',
		task.get('user_context', ''),
		'',
		'## Task',
		task.get('task', ''),
		'',
		'## Analytical Goals'
	]
	lines += [f'- {item}' for item in task.get('analytical_goals', [])]
	lines += ['', '## Interaction Expectation', task.get('interaction_expectation', '')]
	lines += ['', '## Data Access']
	lines += data_access_text(task.get('data_access', {}))
	lines += ['', '## Implementation Constraints']
	lines += [f'- {item}' for item in task.get('implementation_constraints', [])]
	return '\n'.join(lines)
