from __future__ import annotations

import argparse
import base64
import json
import random
import re
from pathlib import Path
from typing import Any

from dasharena.judge_prompt import compact_task_text as shared_compact_task_text
from dasharena.judge_prompt import compact_trajectory_text as shared_compact_trajectory_text


PREFERENCES = {'A is better', 'B is better', "it's a tie"}
SCREENSHOT_CAPTION_RE = re.compile(r'^([AB]):\s+(.+\.png)\s*$')


def read_json(path: Path) -> Any:
	return json.loads(path.read_text(encoding = 'utf-8'))


def write_json(path: Path, data: Any) -> None:
	path.parent.mkdir(parents = True, exist_ok = True)
	path.write_text(json.dumps(data, ensure_ascii = False, indent = 2), encoding = 'utf-8')


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
	path.parent.mkdir(parents = True, exist_ok = True)
	path.write_text('\n'.join(json.dumps(row, ensure_ascii = False) for row in rows) + '\n', encoding = 'utf-8')


def normalize_preference(value: Any) -> str | None:
	text = str(value or '').strip().lower()
	if text.startswith('a is better'):
		return 'A is better'
	if text.startswith('b is better'):
		return 'B is better'
	if 'tie' in text or 'both are good' in text or 'both are bad' in text:
		return "it's a tie"
	return None


def invert_preference(value: str) -> str:
	if value == 'A is better':
		return 'B is better'
	if value == 'B is better':
		return 'A is better'
	return value


def swap_reason_text(text: str) -> str:
	pairs = [
		(r'\bDashboard A\b', '__DASHBOARD_A__'),
		(r'\bDashboard B\b', '__DASHBOARD_B__'),
		(r'\bdashboard A\b', '__dashboard_a__'),
		(r'\bdashboard B\b', '__dashboard_b__'),
		(r'\bCandidate A\b', '__CANDIDATE_A__'),
		(r'\bCandidate B\b', '__CANDIDATE_B__'),
		(r'\bcandidate A\b', '__candidate_a__'),
		(r'\bcandidate B\b', '__candidate_b__'),
		(r"\bA's\b", '__A_POS__'),
		(r"\bB's\b", '__B_POS__'),
		(r'\bA’s\b', '__A_CURLY_POS__'),
		(r'\bB’s\b', '__B_CURLY_POS__'),
		(r"\bA\b(?=\s+(?:is|was|has|had|also|provides|shows|demonstrates|delivers|offers|covers|uses|appears|includes|lacks|fails|failed|could|couldn't|can|cannot|would|remained|eventually|actually|does|didn't|executes|produced|gracefully|being|with|at|making|but)\b)", '__A_SUBJECT__'),
		(r"\bB\b(?=\s+(?:is|was|has|had|also|provides|shows|demonstrates|delivers|offers|covers|uses|appears|includes|lacks|fails|failed|could|couldn't|can|cannot|would|remained|eventually|actually|does|didn't|executes|produced|gracefully|being|with|at|making|but)\b)", '__B_SUBJECT__'),
		(r'\bA\b(?=\s*[:(]\s*(?:steps?|errors?|[0-9]+/))', '__A_STEP__'),
		(r'\bB\b(?=\s*[:(]\s*(?:steps?|errors?|[0-9]+/))', '__B_STEP__'),
		(r'(?<=[Tt]han )\bA\b|(?<=[Vv]ersus )\bA\b|(?<=[Vv]s )\bA\b|(?<=[Ii]n )\bA\b|(?<=[Ww]ithin )\bA\b|(?<=[Ff]or )\bA\b|(?<=[Ff]rom )\bA\b|(?<=[Cc]ompared to )\bA\b|(?<=[Cc]ompared with )\bA\b', '__A_OBJECT__'),
		(r'(?<=[Tt]han )\bB\b|(?<=[Vv]ersus )\bB\b|(?<=[Vv]s )\bB\b|(?<=[Ii]n )\bB\b|(?<=[Ww]ithin )\bB\b|(?<=[Ff]or )\bB\b|(?<=[Ff]rom )\bB\b|(?<=[Cc]ompared to )\bB\b|(?<=[Cc]ompared with )\bB\b', '__B_OBJECT__')
	]
	for pattern, placeholder in pairs:
		text = re.sub(pattern, placeholder, text)
	return (
		text
		.replace('__DASHBOARD_A__', 'Dashboard B')
		.replace('__DASHBOARD_B__', 'Dashboard A')
		.replace('__dashboard_a__', 'dashboard B')
		.replace('__dashboard_b__', 'dashboard A')
		.replace('__CANDIDATE_A__', 'Candidate B')
		.replace('__CANDIDATE_B__', 'Candidate A')
		.replace('__candidate_a__', 'candidate B')
		.replace('__candidate_b__', 'candidate A')
		.replace('__A_POS__', "B's")
		.replace('__B_POS__', "A's")
		.replace('__A_CURLY_POS__', 'B’s')
		.replace('__B_CURLY_POS__', 'A’s')
		.replace('__A_SUBJECT__', 'B')
		.replace('__B_SUBJECT__', 'A')
		.replace('__A_STEP__', 'B')
		.replace('__B_STEP__', 'A')
		.replace('__A_OBJECT__', 'B')
		.replace('__B_OBJECT__', 'A')
	)


def swap_label_references(value: Any) -> Any:
	if isinstance(value, str):
		return swap_reason_text(value)
	if isinstance(value, list):
		return [swap_label_references(item) for item in value]
	if isinstance(value, dict):
		return {key: swap_label_references(item) for key, item in value.items()}
	return value


def swapped_teacher_result(result: dict[str, Any]) -> dict[str, Any]:
	return {
		'preference': invert_preference(normalize_preference(result.get('preference')) or "it's a tie"),
		'reason': swap_label_references(result.get('reason') or ''),
		'a_strengths': swap_label_references(result.get('b_strengths', [])),
		'a_weaknesses': swap_label_references(result.get('b_weaknesses', [])),
		'b_strengths': swap_label_references(result.get('a_strengths', [])),
		'b_weaknesses': swap_label_references(result.get('a_weaknesses', []))
	}


def teacher_output(result: dict[str, Any], target_mode: str) -> str:
	preference = normalize_preference(result.get('preference'))
	if preference not in PREFERENCES:
		raise ValueError(f'unknown preference: {result.get("preference")}')
	if target_mode == 'preference':
		return json.dumps({'preference': preference}, ensure_ascii = False)
	keys = ['reason', 'a_strengths', 'a_weaknesses', 'b_strengths', 'b_weaknesses']
	payload: dict[str, Any] = {'preference': preference}
	payload.update({key: result.get(key, [] if key.endswith('s') else '') for key in keys})
	return json.dumps(payload, ensure_ascii = False, indent = 2)


def safe_name(text: str) -> str:
	return re.sub(r'[^A-Za-z0-9_.-]+', '_', text).strip('_')


def screenshot_key(caption: str) -> tuple[str, str] | None:
	match = SCREENSHOT_CAPTION_RE.match(caption)
	if not match:
		return None
	label, name = match.groups()
	if name == 'initial.png':
		return label, name
	if name.startswith('page_'):
		parts = name.split('_', 2)
		if len(parts) == 3:
			return label, parts[2]
	return label, name


def decode_data_url(url: str) -> bytes:
	if not url.startswith('data:'):
		raise ValueError('not a data URL')
	_, data = url.split(',', 1)
	return base64.b64decode(data)


def compact_task_text(text: str) -> str:
	return shared_compact_task_text(text)


def filter_text_part(text: str, text_mode: str, trajectory_mode: str) -> str | None:
	if text_mode in {'no_schema', 'compact'} and text.startswith('Dataset schema:\n'):
		return None
	if text_mode == 'compact':
		text = compact_task_text(text)
	if trajectory_mode == 'summary':
		text = shared_compact_trajectory_text(text)
	return text


def convert_messages(messages: list[dict[str, Any]], image_dir: Path, sample_id: str, materialize_images: bool, text_mode: str, trajectory_mode: str = 'raw') -> list[dict[str, Any]]:
	converted: list[dict[str, Any]] = []
	image_index = 0
	for message in messages:
		content = message.get('content')
		if not isinstance(content, list):
			if isinstance(content, str):
				text = filter_text_part(content, text_mode, trajectory_mode)
				if text is None:
					continue
				converted.append({**message, 'content': text})
			else:
				converted.append(dict(message))
			continue
		parts: list[dict[str, Any]] = []
		seen_screenshots: set[tuple[str, str]] = set()
		index = 0
		while index < len(content):
			part = content[index]
			next_part = content[index + 1] if index + 1 < len(content) else None
			if part.get('type') == 'text' and isinstance(next_part, dict) and next_part.get('type') == 'image_url':
				key = screenshot_key(str(part.get('text') or ''))
				if key is not None:
					if key in seen_screenshots:
						index += 2
						continue
					seen_screenshots.add(key)
				text = filter_text_part(str(part.get('text') or ''), text_mode, trajectory_mode)
				if text is not None:
					parts.append({**part, 'text': text})
				part = next_part
				index += 2
			else:
				index += 1
			if part.get('type') != 'image_url':
				if part.get('type') == 'text':
					text = filter_text_part(str(part.get('text') or ''), text_mode, trajectory_mode)
					if text is not None:
						parts.append({**part, 'text': text})
				else:
					parts.append(part)
				continue
			url = str(part.get('image_url', {}).get('url') or '')
			if materialize_images and url.startswith('data:image/'):
				image_index += 1
				relative = Path('images') / f'{sample_id}_{image_index:03d}.png'
				target = image_dir / relative.name
				if not target.exists():
					target.write_bytes(decode_data_url(url))
				parts.append({'type': 'image', 'image': relative.as_posix()})
			else:
				parts.append({'type': 'image', 'image': url})
		converted.append({'role': message['role'], 'content': parts})
	return converted


def judge_trace_path(judge_path: Path) -> Path:
	return judge_path.parent / 'judge_traces' / f'{judge_path.stem}.messages.json'


def text_chars(messages: list[dict[str, Any]]) -> int:
	total = 0
	for message in messages:
		content = message.get('content')
		if isinstance(content, str):
			total += len(content)
		elif isinstance(content, list):
			total += sum(len(part.get('text', '')) for part in content)
	return total


def image_count(messages: list[dict[str, Any]]) -> int:
	total = 0
	for message in messages:
		content = message.get('content')
		if isinstance(content, list):
			total += sum(1 for part in content if part.get('type') == 'image')
	return total


def swap_label_prefix(text: str) -> str:
	prefixes = [
		('A trajectory report:', 'B trajectory report:'),
		('B trajectory report:', 'A trajectory report:'),
		('A page/tab screenshots', 'B page/tab screenshots'),
		('B page/tab screenshots', 'A page/tab screenshots'),
		('A: ', 'B: '),
		('B: ', 'A: ')
	]
	for left, right in prefixes:
		if text.startswith(left):
			return right + text[len(left):]
	return text


def relabel_parts(parts: list[dict[str, Any]]) -> list[dict[str, Any]]:
	relabelled: list[dict[str, Any]] = []
	for part in parts:
		if part.get('type') == 'text':
			relabelled.append({**part, 'text': swap_label_prefix(str(part.get('text') or ''))})
		else:
			relabelled.append(part)
	return relabelled


def swap_user_content(content: list[dict[str, Any]]) -> list[dict[str, Any]]:
	groups: dict[str, list[dict[str, Any]]] = {'neutral': [], 'a_traj': [], 'b_traj': [], 'a_shots': [], 'b_shots': []}
	mode = 'neutral'
	for part in content:
		text = str(part.get('text') or '') if part.get('type') == 'text' else ''
		if text.startswith('A trajectory report:'):
			mode = 'a_traj'
		elif text.startswith('B trajectory report:'):
			mode = 'b_traj'
		elif text == 'A page/tab screenshots':
			mode = 'a_shots'
		elif text == 'B page/tab screenshots':
			mode = 'b_shots'
		groups[mode].append(part)
	return (
		groups['neutral']
		+ relabel_parts(groups['b_traj'])
		+ relabel_parts(groups['a_traj'])
		+ relabel_parts(groups['b_shots'])
		+ relabel_parts(groups['a_shots'])
	)


def swapped_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
	swapped: list[dict[str, Any]] = []
	for message in messages:
		content = message.get('content')
		if message.get('role') == 'user' and isinstance(content, list):
			swapped.append({**message, 'content': swap_user_content(content)})
		else:
			swapped.append(message)
	return swapped


def row_from_messages(task_dir: Path, judge_path: Path, trace_path: Path, trace: dict[str, Any], sample_id: str, preference: str, messages: list[dict[str, Any]], target_mode: str, text_mode: str, trajectory_mode: str, is_swapped: bool) -> dict[str, Any]:
	return {
		'id': sample_id,
		'task_id': task_dir.name,
		'judge_file': str(judge_path),
		'trace_file': str(trace_path),
		'teacher_model': trace.get('model'),
		'label': preference,
		'target_mode': target_mode,
		'text_mode': text_mode,
		'trajectory_mode': trajectory_mode,
		'is_swapped_augmentation': is_swapped,
		'text_chars': text_chars(messages),
		'image_count': image_count(messages),
		'messages': messages
	}


def collect_rows(run_dir: Path, out_dir: Path, target_mode: str, materialize_images: bool, text_mode: str, trajectory_mode: str, swap_augment: bool) -> list[dict[str, Any]]:
	image_dir = out_dir / 'images'
	image_dir.mkdir(parents = True, exist_ok = True)
	rows: list[dict[str, Any]] = []
	for task_dir in sorted(path for path in run_dir.iterdir() if path.is_dir()):
		for judge_path in sorted(task_dir.glob('judge_*.json')):
			trace_path = judge_trace_path(judge_path)
			if not trace_path.exists():
				continue
			result = read_json(judge_path)
			preference = normalize_preference(result.get('preference'))
			if preference not in PREFERENCES:
				continue
			trace = read_json(trace_path)
			sample_id = safe_name(f'{task_dir.name}__{judge_path.stem}')
			messages = convert_messages(trace['messages'], image_dir, sample_id, materialize_images, text_mode, trajectory_mode)
			messages.append({'role': 'assistant', 'content': teacher_output(result, target_mode)})
			rows.append(row_from_messages(task_dir, judge_path.relative_to(run_dir), trace_path.relative_to(run_dir), trace, sample_id, preference, messages, target_mode, text_mode, trajectory_mode, False))
			if swap_augment:
				swapped_result = swapped_teacher_result(result)
				swapped_preference = normalize_preference(swapped_result.get('preference'))
				if swapped_preference not in PREFERENCES:
					continue
				input_messages = messages[:-1]
				swapped_input = swapped_messages(input_messages)
				swapped_input.append({'role': 'assistant', 'content': teacher_output(swapped_result, target_mode)})
				rows.append(row_from_messages(task_dir, judge_path.relative_to(run_dir), trace_path.relative_to(run_dir), trace, f'{sample_id}__swap', swapped_preference, swapped_input, target_mode, text_mode, trajectory_mode, True))
	return rows


def split_by_task(rows: list[dict[str, Any]], seed: int, dev_ratio: float, test_ratio: float) -> dict[str, list[dict[str, Any]]]:
	tasks = sorted({row['task_id'] for row in rows})
	random.Random(seed).shuffle(tasks)
	n_test = max(1, round(len(tasks) * test_ratio)) if len(tasks) >= 3 else 0
	n_dev = max(1, round(len(tasks) * dev_ratio)) if len(tasks) - n_test >= 3 else 0
	test_tasks = set(tasks[:n_test])
	dev_tasks = set(tasks[n_test:n_test + n_dev])
	splits = {'train': [], 'dev': [], 'test': []}
	for row in rows:
		if row['task_id'] in test_tasks:
			splits['test'].append(row)
		elif row['task_id'] in dev_tasks:
			splits['dev'].append(row)
		else:
			splits['train'].append(row)
	return splits


def main() -> None:
	parser = argparse.ArgumentParser()
	parser.add_argument('--run-dir', required = True)
	parser.add_argument('--out-dir', required = True)
	parser.add_argument('--target-mode', choices = ['full_json', 'preference'], default = 'full_json')
	parser.add_argument('--text-mode', choices = ['full', 'no_schema', 'compact'], default = 'full')
	parser.add_argument('--trajectory-mode', choices = ['raw', 'summary'], default = 'raw')
	parser.add_argument('--swap-augment', action = 'store_true')
	parser.add_argument('--seed', type = int, default = 20260710)
	parser.add_argument('--dev-ratio', type = float, default = 0.1)
	parser.add_argument('--test-ratio', type = float, default = 0.15)
	parser.add_argument('--keep-data-urls', action = 'store_true')
	args = parser.parse_args()
	run_dir = Path(args.run_dir).resolve()
	out_dir = Path(args.out_dir).resolve()
	rows = collect_rows(run_dir, out_dir, args.target_mode, not args.keep_data_urls, args.text_mode, args.trajectory_mode, args.swap_augment)
	splits = split_by_task(rows, args.seed, args.dev_ratio, args.test_ratio)
	for split, split_rows in splits.items():
		write_jsonl(out_dir / f'{split}.jsonl', split_rows)
	write_json(out_dir / 'manifest.json', {
		'run_dir': str(run_dir),
		'target_mode': args.target_mode,
		'text_mode': args.text_mode,
		'trajectory_mode': args.trajectory_mode,
		'swap_augment': args.swap_augment,
		'num_samples': len(rows),
		'splits': {split: len(split_rows) for split, split_rows in splits.items()},
		'text_chars': {
			'max': max((row['text_chars'] for row in rows), default = 0),
			'avg': round(sum(row['text_chars'] for row in rows) / len(rows), 2) if rows else 0
		},
		'images': {
			'max': max((row['image_count'] for row in rows), default = 0),
			'avg': round(sum(row['image_count'] for row in rows) / len(rows), 2) if rows else 0
		},
		'tasks': sorted({row['task_id'] for row in rows})
	})
	print(json.dumps(read_json(out_dir / 'manifest.json'), ensure_ascii = False, indent = 2))


if __name__ == '__main__':
	main()
