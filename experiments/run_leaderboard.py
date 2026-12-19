from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import random
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import openai

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dasharena.io_utils import read_json, write_json
from dasharena.judge_prompt import build_judge_messages


ROOT = Path(__file__).resolve().parents[1]
DATASET = Path(os.environ.get('DASHARENA_DATASET', ROOT.parent / 'dataset')).resolve()
BENCHMARK_ROOT = DATASET / 'dasharena_benchmark_234'
TRAIN_ROOT = DATASET / 'judge_sft'
RUN_ROOT = Path(os.environ.get('DASHARENA_JUDGE_RUN_ROOT', ROOT / 'outputs' / 'leaderboard'))
BASE_URL = os.environ.get('DASHARENA_JUDGE_BASE_URL', 'http://127.0.0.1:18000/v1')
MODEL = os.environ.get('DASHARENA_JUDGE_MODEL', 'dasharena-open-judge')
CANDIDATES = ['human_baseline', 'claude-opus-4-6', 'deepseek-v4-pro', 'gemini-3.5-flash', 'glm-5.2', 'gpt-5.5', 'grok-4.3', 'kimi-k2.7-code']
WORKERS = int(os.environ.get('DASHARENA_JUDGE_WORKERS', '12'))
MAX_TOKENS = int(os.environ.get('DASHARENA_JUDGE_MAX_TOKENS', '1024'))
SEED = 20260715
LOCK = threading.Lock()


def parse_output(output: str) -> dict[str, Any]:
	try:
		result = json.loads(output)
	except json.JSONDecodeError:
		start, end = output.find('{'), output.rfind('}')
		if start < 0 or end <= start:
			raise
		result = json.loads(output[start:end + 1])
	if result.get('preference') not in {'A is better', 'B is better', "it's a tie", 'both are good', 'both are bad'}:
		raise ValueError('invalid preference')
	return result


def preference_logits(preference: str, content: list[Any]) -> dict[str, Any]:
	wanted = preference.split()[0].lower().replace("'", '')
	target = next((item for item in content[:30] if item.token.strip().lower().replace("'", '') == wanted), None)
	if target is None:
		return {'available': False}
	top: dict[str, float] = {}
	for item in target.top_logprobs:
		key = item.token.strip().lower()
		top[key] = max(top.get(key, -math.inf), item.logprob)
	logprob_a, logprob_b = top.get('a'), top.get('b')
	probability_a = 1 / (1 + math.exp(logprob_b - logprob_a)) if logprob_a is not None and logprob_b is not None else None
	return {
		'available': probability_a is not None,
		'token': target.token,
		'token_logprob': target.logprob,
		'logprob_a': logprob_a,
		'logprob_b': logprob_b,
		'probability_a_binary_normalized': probability_a,
		'top_logprobs': [{'token': item.token, 'logprob': item.logprob} for item in target.top_logprobs],
	}


def training_metadata() -> tuple[set[str], set[tuple[str, str, str]]]:
	manifest = read_json(TRAIN_ROOT / 'manifest.json')
	tasks = set(manifest['train_tasks'])
	pairs = set()
	with (TRAIN_ROOT / 'train.jsonl').open(encoding = 'utf-8') as handle:
		for line in handle:
			row = json.loads(line)
			if row.get('is_swapped_augmentation'):
				continue
			a, b = sorted((str(row.get('candidate_a', '')), str(row.get('candidate_b', ''))))
			pairs.add((str(row.get('task_id', '')), a, b))
	return tasks, pairs


def build_plan() -> list[dict[str, Any]]:
	path = RUN_ROOT / 'pair_plan.json'
	if path.exists():
		return read_json(path)['pairs']
	train_tasks, train_pairs = training_metadata()
	rng = random.Random(SEED)
	pairs = []
	for item in read_json(BENCHMARK_ROOT / 'manifest.json')['items']:
		task_dir = BENCHMARK_ROOT / item['path']
		names = [name for name in CANDIDATES if (task_dir / name / 'trajectory_report.json').exists() and (task_dir / name / 'initial.png').exists()]
		for canonical_a, canonical_b in itertools.combinations(names, 2):
			swapped = rng.random() < .5
			visible_a, visible_b = (canonical_b, canonical_a) if swapped else (canonical_a, canonical_b)
			raw_id = f'randomized-v1|{item["case_id"]}|{canonical_a}|{canonical_b}'
			pairs.append({
				'pair_id': hashlib.sha1(raw_id.encode()).hexdigest()[:16],
				'case_id': item['case_id'],
				'task_dir': str(task_dir),
				'canonical_a': canonical_a,
				'canonical_b': canonical_b,
				'candidate_a': visible_a,
				'candidate_b': visible_b,
				'orientation_swapped': swapped,
				'judge_training_task_seen': item['case_id'] in train_tasks,
				'judge_training_pair_seen': (item['case_id'], canonical_a, canonical_b) in train_pairs,
			})
	pairs.sort(key = lambda row: (row['judge_training_task_seen'], row['case_id'], row['pair_id']))
	position_counts = {name: {'a': sum(row['candidate_a'] == name for row in pairs), 'b': sum(row['candidate_b'] == name for row in pairs)} for name in CANDIDATES}
	write_json(path, {'seed': SEED, 'count': len(pairs), 'swapped': sum(row['orientation_swapped'] for row in pairs), 'position_counts': position_counts, 'pairs': pairs})
	return pairs


def judge_one(client: openai.OpenAI, pair: dict[str, Any]) -> dict[str, Any]:
	started = time.perf_counter()
	task_dir = Path(pair['task_dir'])
	messages = build_judge_messages(
		read_json(task_dir / 'generation_task.json'),
		read_json(task_dir / 'dataset_schema.json'),
		task_dir / pair['candidate_a'],
		task_dir / pair['candidate_b'],
	)
	last_error = ''
	for attempt in range(1, 4):
		try:
			response = client.chat.completions.create(
				model = MODEL,
				messages = messages,
				max_tokens = MAX_TOKENS,
				temperature = 0,
				logprobs = True,
				top_logprobs = 20,
			)
			choice = response.choices[0]
			output = choice.message.content or ''
			result = parse_output(output)
			logits = preference_logits(result['preference'], choice.logprobs.content) if choice.logprobs else {'available': False}
			return {
				**pair,
				'status': 'ok',
				'preference': result['preference'],
				'result': result,
				'output': output,
				'preference_logits': logits,
				'finish_reason': choice.finish_reason,
				'usage': {'prompt_tokens': response.usage.prompt_tokens, 'completion_tokens': response.usage.completion_tokens},
				'attempts': attempt,
				'elapsed_seconds': round(time.perf_counter() - started, 3),
			}
		except (openai.APIConnectionError, openai.APITimeoutError, openai.InternalServerError) as exc:
			last_error = str(exc)
			time.sleep(2 * attempt)
		except Exception as exc:
			return {**pair, 'status': 'invalid_output', 'error': str(exc), 'attempts': attempt, 'elapsed_seconds': round(time.perf_counter() - started, 3)}
	return {**pair, 'status': 'error', 'error': last_error, 'attempts': 3, 'elapsed_seconds': round(time.perf_counter() - started, 3)}


def main() -> None:
	RUN_ROOT.mkdir(parents = True, exist_ok = True)
	result_dir = RUN_ROOT / 'results'
	result_dir.mkdir(exist_ok = True)
	pairs = [p for p in build_plan() if not p['judge_training_task_seen']]
	existing = {path.stem: read_json(path) for path in result_dir.glob('*.json')}
	terminal = {pair_id for pair_id, record in existing.items() if record.get('status') in {'ok', 'invalid_output'}}
	pending = [pair for pair in pairs if pair['pair_id'] not in terminal]
	limit = int(os.environ.get('DASHARENA_SMOKE_LIMIT', '0'))
	if limit:
		pending = pending[:limit]
	client = openai.OpenAI(base_url = BASE_URL, api_key = 'local', timeout = 300, max_retries = 0)
	started = time.time()
	completed = len(terminal) if not limit else 0
	errors = sum(record.get('status') == 'invalid_output' for pair_id, record in existing.items() if pair_id in terminal)
	logits_available = sum(record.get('preference_logits', {}).get('available', False) for pair_id, record in existing.items() if pair_id in terminal)
	preferences = Counter(record.get('preference') for pair_id, record in existing.items() if pair_id in terminal and record.get('status') == 'ok')
	with ThreadPoolExecutor(max_workers = WORKERS) as executor:
		futures = {executor.submit(judge_one, client, pair): pair for pair in pending}
		for future in as_completed(futures):
			record = future.result()
			write_json(result_dir / f'{record["pair_id"]}.json', record)
			completed += 1
			errors += record['status'] != 'ok'
			if record['status'] == 'ok':
				preferences[record['preference']] += 1
				logits_available += record.get('preference_logits', {}).get('available', False)
			with LOCK:
				write_json(RUN_ROOT / 'status.json', {
					'done': completed,
					'total': len(pairs) if not limit else len(pending),
					'errors': errors,
					'logits_available': logits_available,
					'preferences': dict(preferences),
					'elapsed_seconds': round(time.time() - started, 3),
					'last': {key: record.get(key) for key in ('pair_id', 'case_id', 'status', 'preference')},
				})


if __name__ == '__main__':
	main()
