from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any
from urllib.parse import quote

import openai
import pandas as pd

from dasharena.io_utils import extract_json, image_part, read_json, write_json
from dasharena.llm_logging import chat_completion


READ_CSV_OPTIONS = {'low_memory': False, 'encoding_errors': 'replace'}
SCHEMA_PROFILE_ROWS = 50000


def screenshot_paths(dashboard_dir: Path) -> list[Path]:
	return sorted((dashboard_dir / 'screenshots').glob('*.png'))


def local_name(tag: str) -> str:
	return tag.rsplit('}', 1)[-1]


def twb_action_summary(dashboard_dir: Path) -> dict[str, Any]:
	path = next((dashboard_dir / 'twb').glob('*.twb'), None)
	if path is None:
		return {'actions': [], 'action_count': 0}
	root = ET.parse(path).getroot()
	actions = []
	for node in root.iter():
		if local_name(node.tag) not in {'action', 'edit-group-action'}:
			continue
		actions.append({
			'kind': local_name(node.tag),
			'name': node.get('name'),
			'caption': node.get('caption'),
			'attributes': node.attrib
		})
	return {'twb_file': path.name, 'actions': actions[:100], 'action_count': len(actions)}


def csv_dir(root: Path) -> Path:
	if root.name == 'data':
		return root
	if (root / 'data').exists():
		return root / 'data'
	return root / 'csv'


def json_value(value: Any) -> Any:
	if hasattr(value, 'item'):
		value = value.item()
	if pd.isna(value):
		return None
	if isinstance(value, str):
		return value[:120]
	if isinstance(value, int | float | bool):
		return value
	return str(value)[:120]


def examples(series: pd.Series, limit: int = 5) -> list[Any]:
	values = []
	for value in series.dropna().drop_duplicates().head(limit):
		item = json_value(value)
		if item is not None and item not in values:
			values.append(item)
	return values


def csv_row_count(path: Path) -> int:
	count = 0
	with path.open('rb') as file:
		for chunk in iter(lambda: file.read(1024 * 1024), b''):
			count += chunk.count(b'\n')
	return max(0, count - 1)


def schema_frame(path: Path) -> pd.DataFrame:
	try:
		return pd.read_csv(path, nrows = SCHEMA_PROFILE_ROWS, **READ_CSV_OPTIONS)
	except Exception:
		return pd.read_csv(path, nrows = SCHEMA_PROFILE_ROWS, engine = 'python', on_bad_lines = 'skip', encoding_errors = 'replace')


def dataset_schema(data_root: Path) -> dict[str, Any]:
	tables = []
	source_dir = csv_dir(data_root)
	for path in sorted(source_dir.glob('*.csv')):
		df = schema_frame(path)
		encoded_name = quote(path.name, safe = '')
		tables.append({
			'file': path.name,
			'endpoint': f'/data/{encoded_name}',
			'rows': csv_row_count(path),
			'bytes': path.stat().st_size,
			'profiled_rows': int(len(df)),
			'fields': [
				{
					'name': str(column),
					'dtype': str(df[column].dtype),
					'non_null': int(df[column].notna().sum()),
					'examples': examples(df[column])
				}
				for column in df.columns
			]
		})
	schema: dict[str, Any] = {'tables': tables}
	sampling_path = data_root / 'data_sampling.json'
	if sampling_path.exists():
		schema['sampling'] = read_json(sampling_path)
	return schema


def seed_messages(dashboard_dir: Path, schema: dict[str, Any]) -> list[dict[str, Any]]:
	system = '''You convert a human-authored reference dashboard into a dashboard generation task seed.
Return strict JSON with exactly these keys:
- title: short task title.
- user_context: who will use the dashboard and in what decision context.
- task: one concise natural-language dashboard generation task. It should describe the desired analytical product, not a pixel-level reproduction request.
- analytical_goals: concrete questions or analytical capabilities the generated dashboard should support.
- interaction_expectation: natural-language expectation for useful interactive exploration. Mention specific interaction ideas only when they are clearly grounded in the reference dashboard or necessary for the task.

Follow these dimensions exactly. Do not add separate fields for chart lists, layout requirements, implementation constraints, or evaluation details.'''
	system += '\nDo not copy exact KPI values, record counts, percentages, or screenshot-specific numbers into the task seed. The CSVs provided to target models may be sampled for evaluation practicality, so the seed should describe analytical intent and capabilities rather than requiring any fixed value from the reference dashboard.'
	content: list[dict[str, Any]] = [
		{'type': 'text', 'text': f'Reference dashboard directory: {dashboard_dir.name}'},
		{'type': 'text', 'text': 'Dataset schema:\n' + json.dumps(schema, ensure_ascii = False, indent = 2)},
		{'type': 'text', 'text': 'Extracted Tableau interaction metadata:\n' + json.dumps(twb_action_summary(dashboard_dir), ensure_ascii = False, indent = 2)}
	]
	for path in screenshot_paths(dashboard_dir):
		content.append({'type': 'text', 'text': f'Reference screenshot: {path.name}'})
		content.append(image_part(path))
	return [{'role': 'system', 'content': system}, {'role': 'user', 'content': content}]


def generate_task_seed(
	client: openai.OpenAI,
	dashboard_dir: Path,
	out_path: Path,
	model: str = 'claude-opus-4-6',
	max_tokens: int = 32000,
	log_path: Path | None = None,
	schema: dict[str, Any] | None = None
) -> dict[str, Any]:
	schema = schema or dataset_schema(dashboard_dir)
	response = chat_completion(client, log_path, 'seed_generation', model, seed_messages(dashboard_dir, schema), max_tokens)
	seed = extract_json(response.choices[0].message.content or '')
	write_json(out_path, seed)
	return seed
