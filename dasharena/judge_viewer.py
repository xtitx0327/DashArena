from __future__ import annotations

import json
import mimetypes
import os
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, unquote, urlparse


ROOT = Path(__file__).resolve().parents[1]
APP_DIR = ROOT / 'dasharena' / 'judge_viewer_app'
RUN_DIR = Path(os.environ.get('DASHARENA_RUN_DIR', ROOT / 'dasharena_runs' / 'multi_model_10')).resolve()
PORT = int(os.environ.get('DASHARENA_VIEWER_PORT', '8890'))
JUDGE_RE = re.compile(r'^judge_(.+)__vs__(.+)\.json$')


def read_text(path: Path) -> str:
	return path.read_text(encoding = 'utf-8')


def read_json(path: Path) -> Any:
	return json.loads(read_text(path))


def is_within(path: Path, parent: Path) -> bool:
	try:
		path.resolve().relative_to(parent.resolve())
		return True
	except ValueError:
		return False


def json_response(handler: BaseHTTPRequestHandler, value: Any) -> None:
	body = json.dumps(value, ensure_ascii = False, indent = 2).encode('utf-8')
	handler.send_response(200)
	handler.send_header('Content-Type', 'application/json; charset=utf-8')
	handler.send_header('Content-Length', str(len(body)))
	handler.end_headers()
	handler.wfile.write(body)


def text_response(handler: BaseHTTPRequestHandler, status: int, text: str) -> None:
	body = text.encode('utf-8')
	handler.send_response(status)
	handler.send_header('Content-Type', 'text/plain; charset=utf-8')
	handler.send_header('Content-Length', str(len(body)))
	handler.end_headers()
	handler.wfile.write(body)


def task_dirs() -> list[Path]:
	return sorted(path for path in RUN_DIR.iterdir() if path.is_dir())


def parse_judge_name(path: Path) -> tuple[str, str] | None:
	match = JUDGE_RE.match(path.name)
	if not match:
		return None
	return match.group(1), match.group(2)


def screenshot_items(task_dir: Path, model: str) -> list[dict[str, str]]:
	model_dir = task_dir / model
	names = ['initial.png'] + sorted(path.name for path in model_dir.glob('page_*.png'))
	items: list[dict[str, str]] = []
	for name in names:
		path = model_dir / name
		if path.exists():
			rel = path.relative_to(RUN_DIR).as_posix()
			items.append({'name': name, 'url': f'/asset/{rel}'})
	return items


def optional_json(path: Path) -> Any:
	return read_json(path) if path.exists() else None


def candidate_payload(task_dir: Path, model: str) -> dict[str, Any]:
	model_dir = task_dir / model
	return {
		'model': model,
		'run_url': f'/run/{quote(task_dir.name)}/{quote(model)}/index.html',
		'screenshots': screenshot_items(task_dir, model),
		'trajectory': optional_json(model_dir / 'trajectory.json'),
		'trajectory_report': optional_json(model_dir / 'trajectory_report.json'),
	}


def dashboard_file(path: str) -> Path:
	parts = [unquote(part) for part in path.split('/') if part]
	if len(parts) < 4 or parts[0] != 'run':
		raise FileNotFoundError(path)
	task, model = parts[1], parts[2]
	rel = Path(*parts[3:])
	target = (RUN_DIR / task / model / rel).resolve()
	if not is_within(target, RUN_DIR / task / model):
		raise FileNotFoundError(path)
	return target


def data_file(handler: BaseHTTPRequestHandler, path: str) -> Path:
	name = unquote(path.removeprefix('/data/'))
	referer = handler.headers.get('Referer', '')
	parts = [unquote(part) for part in urlparse(referer).path.split('/') if part]
	if len(parts) >= 3 and parts[0] == 'run':
		target = (RUN_DIR / parts[1] / 'data' / name).resolve()
		if is_within(target, RUN_DIR / parts[1] / 'data') and target.exists():
			return target
	matches = sorted(RUN_DIR.glob(f'*/data/{name}'))
	if matches:
		return matches[0].resolve()
	raise FileNotFoundError(name)


def list_pairs() -> dict[str, Any]:
	pairs: list[dict[str, str]] = []
	for task_dir in task_dirs():
		for judge_path in sorted(task_dir.glob('judge_*.json')):
			models = parse_judge_name(judge_path)
			if not models:
				continue
			judge = read_json(judge_path)
			pairs.append({
				'task': task_dir.name,
				'judge_file': judge_path.name,
				'a_model': models[0],
				'b_model': models[1],
				'preference': judge.get('preference', ''),
			})
	return {'run_dir': str(RUN_DIR), 'pairs': pairs}


def pair_payload(task: str, judge_file: str) -> dict[str, Any]:
	task_dir = (RUN_DIR / task).resolve()
	if not is_within(task_dir, RUN_DIR):
		raise FileNotFoundError(task)
	judge_path = task_dir / judge_file
	models = parse_judge_name(judge_path)
	if not models:
		raise FileNotFoundError(judge_file)
	a_model, b_model = models
	return {
		'task': task_dir.name,
		'a_model': a_model,
		'b_model': b_model,
		'task_instruction': read_text(task_dir / 'generation_task.md'),
		'dataset_schema': read_json(task_dir / 'dataset_schema.json'),
		'judge': read_json(judge_path),
		'a': candidate_payload(task_dir, a_model),
		'b': candidate_payload(task_dir, b_model),
	}


class JudgeViewerHandler(BaseHTTPRequestHandler):
	def log_message(self, format: str, *args: Any) -> None:
		return

	def do_GET(self) -> None:
		parsed = urlparse(self.path)
		try:
			if parsed.path in {'/', '/index.html'}:
				self.serve_file(APP_DIR / 'index.html')
			elif parsed.path == '/api/pairs':
				json_response(self, list_pairs())
			elif parsed.path == '/api/pair':
				query = parse_qs(parsed.query)
				task = query.get('task', [''])[0]
				judge = query.get('judge', [''])[0]
				json_response(self, pair_payload(task, judge))
			elif parsed.path.startswith('/run/'):
				self.serve_file(dashboard_file(parsed.path))
			elif parsed.path.startswith('/data/'):
				self.serve_file(data_file(self, parsed.path))
			elif parsed.path.startswith('/asset/'):
				rel = unquote(parsed.path.removeprefix('/asset/'))
				path = (RUN_DIR / rel).resolve()
				if not is_within(path, RUN_DIR):
					raise FileNotFoundError(rel)
				self.serve_file(path)
			else:
				text_response(self, 404, 'Not found')
		except FileNotFoundError as error:
			text_response(self, 404, f'Not found: {error}')

	def serve_file(self, path: Path) -> None:
		if not path.exists() or not path.is_file():
			raise FileNotFoundError(path)
		body = path.read_bytes()
		content_type = mimetypes.guess_type(path.name)[0] or 'application/octet-stream'
		self.send_response(200)
		self.send_header('Content-Type', content_type)
		self.send_header('Content-Length', str(len(body)))
		self.end_headers()
		self.wfile.write(body)


def main() -> None:
	server = ThreadingHTTPServer(('127.0.0.1', PORT), JudgeViewerHandler)
	print(f'DashArena Judge Viewer: http://127.0.0.1:{PORT}')
	print(f'Run directory: {RUN_DIR}')
	server.serve_forever()


if __name__ == '__main__':
	main()
