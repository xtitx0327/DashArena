from __future__ import annotations

import random
import shutil
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Self

import pandas as pd

from dasharena.io_utils import write_json


MAX_DATA_BYTES = 10 * 1024 * 1024
SMALL_TABLE_BYTES = 128 * 1024
SMALL_TABLE_BUDGET_BYTES = 2 * 1024 * 1024
SAMPLE_SEED = 20260709
CHUNK_ROWS = 50000
READ_CSV_OPTIONS = {'low_memory': False, 'encoding_errors': 'replace'}
SEEK_SAMPLE_BYTES = 1024 * 1024 * 1024


class SandboxServer:
	def __init__(self, root_dir: Path, port: int = 8765):
		self.root_dir = root_dir.resolve()
		self.port = port
		self.server: ThreadingHTTPServer | None = None
		self.thread: threading.Thread | None = None

	def __enter__(self) -> Self:
		class Handler(SimpleHTTPRequestHandler):
			def __init__(handler_self, *args, **kwargs):
				super().__init__(*args, directory = str(self.root_dir), **kwargs)

			def log_message(handler_self, format: str, *args) -> None:
				return

		self.server = ThreadingHTTPServer(('127.0.0.1', self.port), Handler)
		self.port = int(self.server.server_address[1])
		self.thread = threading.Thread(target = self.server.serve_forever, daemon = True)
		self.thread.start()
		return self

	def __exit__(self, exc_type, exc, tb) -> None:
		if self.server is not None:
			self.server.shutdown()
			self.server.server_close()
		if self.thread is not None:
			self.thread.join(timeout = 2)

	@property
	def base_url(self) -> str:
		return f'http://127.0.0.1:{self.port}'


def write_header_only(source: Path, target: Path) -> None:
	header = pd.read_csv(source, nrows = 0, encoding_errors = 'replace')
	header.to_csv(target, index = False)


def sample_csv(source: Path, target: Path, target_bytes: int, seed: int) -> None:
	if target_bytes <= 0:
		write_header_only(source, target)
		return
	if source.stat().st_size <= target_bytes:
		shutil.copy2(source, target)
		return
	if source.stat().st_size >= SEEK_SAMPLE_BYTES:
		sample_csv_by_seek(source, target, target_bytes, seed)
		return
	tmp = target.with_name(target.name + '.tmp')
	current_source = source
	rng = random.Random(seed)
	try:
		for attempt in range(6):
			frac = min(1.0, max(0.0, target_bytes / max(current_source.stat().st_size, 1) * 0.9))
			first = True
			for chunk in pd.read_csv(current_source, chunksize = CHUNK_ROWS, **READ_CSV_OPTIONS):
				part = chunk if frac >= 1 else chunk.sample(frac = frac, random_state = rng.randrange(1_000_000_000))
				part.to_csv(tmp, index = False, mode = 'w' if first else 'a', header = first)
				first = False
			if not tmp.exists():
				write_header_only(source, tmp)
			if tmp.stat().st_size <= target_bytes or attempt == 5:
				break
			if current_source != source:
				current_source.unlink(missing_ok = True)
			current_source = tmp
			tmp = target.with_name(target.name + f'.tmp{attempt}')
	except Exception:
		for path in [tmp, target.with_name(target.name + '.tmp0'), target.with_name(target.name + '.tmp1')]:
			path.unlink(missing_ok = True)
		sample_csv_by_seek(source, target, target_bytes, seed)
		return
	if tmp.stat().st_size <= target_bytes:
		shutil.move(str(tmp), target)
	else:
		trim_csv(tmp, target, target_bytes)
		tmp.unlink(missing_ok = True)
	if current_source != source:
		current_source.unlink(missing_ok = True)


def sample_csv_by_seek(source: Path, target: Path, target_bytes: int, seed: int) -> None:
	rng = random.Random(seed)
	size = source.stat().st_size
	seen: set[int] = set()
	written = 0
	misses = 0
	with source.open('rb') as inp, target.open('wb') as out:
		header = inp.readline()
		out.write(header)
		written += len(header)
		while written < target_bytes * 0.98 and len(seen) < 50000 and misses < 10000:
			pos = rng.randrange(len(header), max(len(header) + 1, size - 1))
			inp.seek(pos)
			inp.readline()
			line_start = inp.tell()
			line = inp.readline()
			if not line or line_start in seen:
				misses += 1
				continue
			seen.add(line_start)
			if written + len(line) > target_bytes:
				misses += 1
				continue
			out.write(line)
			written += len(line)
			misses = 0


def trim_csv(source: Path, target: Path, target_bytes: int) -> None:
	with source.open('r', encoding = 'utf-8', errors = 'ignore', newline = '') as inp, target.open('w', encoding = 'utf-8', newline = '') as out:
		size = 0
		for line in inp:
			encoded = len(line.encode('utf-8'))
			if size and size + encoded > target_bytes:
				break
			out.write(line)
			size += encoded


def allocation(paths: list[Path], max_total_bytes: int) -> dict[Path, int]:
	total = sum(path.stat().st_size for path in paths)
	if total <= max_total_bytes:
		return {path: path.stat().st_size for path in paths}
	small = [path for path in paths if path.stat().st_size <= SMALL_TABLE_BYTES]
	kept_small = small if sum(path.stat().st_size for path in small) <= SMALL_TABLE_BUDGET_BYTES else []
	large = [path for path in paths if path not in kept_small]
	remaining = max(0, max_total_bytes - sum(path.stat().st_size for path in kept_small))
	large_total = sum(path.stat().st_size for path in large) or 1
	result = {path: path.stat().st_size for path in kept_small}
	for path in large:
		result[path] = int(remaining * path.stat().st_size / large_total)
	return result


def prepare_data(dashboard_dir: Path, out_dir: Path, max_total_bytes: int = MAX_DATA_BYTES) -> dict[str, Any]:
	data_dir = out_dir / 'data'
	data_dir.mkdir(parents = True, exist_ok = True)
	for old in data_dir.glob('*.csv'):
		old.unlink()
	for old in data_dir.glob('*.tmp*'):
		old.unlink()
	paths = sorted((dashboard_dir / 'csv').glob('*.csv'))
	alloc = allocation(paths, max_total_bytes)
	tables = []
	for index, path in enumerate(paths):
		target = data_dir / path.name
		sample_csv(path, target, alloc[path], SAMPLE_SEED + index)
	for attempt in range(max(1, len(paths) * 3)):
		if sum(path.stat().st_size for path in data_dir.glob('*.csv')) <= max_total_bytes:
			break
		largest = max(data_dir.glob('*.csv'), key = lambda path: path.stat().st_size)
		overflow = sum(path.stat().st_size for path in data_dir.glob('*.csv')) - max_total_bytes
		source = next(path for path in paths if path.name == largest.name)
		sample_csv(source, largest, max(0, largest.stat().st_size - overflow - 1024), SAMPLE_SEED + 1000 + attempt)
	for path in paths:
		target = data_dir / path.name
		tables.append({
			'file': path.name,
			'original_bytes': path.stat().st_size,
			'prepared_bytes': target.stat().st_size,
			'sampled': target.stat().st_size < path.stat().st_size
		})
	metadata = {
		'max_total_bytes': max_total_bytes,
		'original_total_bytes': sum(item['original_bytes'] for item in tables),
		'prepared_total_bytes': sum(item['prepared_bytes'] for item in tables),
		'tables': tables
	}
	write_json(out_dir / 'data_sampling.json', metadata)
	return metadata
