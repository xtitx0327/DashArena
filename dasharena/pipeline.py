from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import openai

from dasharena.io_utils import read_json, write_json
from dasharena.model_generation import generate_candidate
from dasharena.sandbox import SandboxServer, prepare_data
from dasharena.seed_generation import dataset_schema, generate_task_seed
from dasharena.task_prompt import build_generation_task, generation_task_text
from dasharena.trajectory_executor import execute_trajectory
from dasharena.vlm_judge import judge_pair


def load_env(path: Path = Path('.env')) -> None:
	if not path.exists():
		return
	for line in path.read_text(encoding = 'utf-8').splitlines():
		if not line.strip() or line.lstrip().startswith('#') or '=' not in line:
			continue
		key, value = line.split('=', 1)
		os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def openai_client() -> openai.OpenAI:
	load_env()
	return openai.OpenAI(
		api_key = os.environ.get('OPENAI_API_KEY'),
		base_url = os.environ.get('OPENAI_BASE_URL'),
		timeout = float(os.environ.get('OPENAI_TIMEOUT_SECONDS', '600')),
		max_retries = int(os.environ.get('OPENAI_MAX_RETRIES', '0'))
	)


def run_pipeline(
	dashboard_dir: Path,
	out_dir: Path,
	seed_model: str = 'claude-opus-4-6',
	generation_model: str = 'claude-sonnet-4-5',
	judge_model: str = 'claude-opus-4-6',
	port: int = 8765
) -> dict[str, Any]:
	client = openai_client()
	out_dir.mkdir(parents = True, exist_ok = True)
	prepare_data(dashboard_dir, out_dir)
	log_path = out_dir / 'llm_calls.json'

	schema_path = out_dir / 'dataset_schema.json'
	schema = dataset_schema(out_dir)
	write_json(schema_path, schema)

	seed_path = out_dir / 'task_seed.json'
	seed = read_json(seed_path) if seed_path.exists() else generate_task_seed(client, dashboard_dir, seed_path, model = seed_model, log_path = log_path, schema = schema)
	task = build_generation_task(seed, schema)
	write_json(out_dir / 'generation_task.json', task)
	(out_dir / 'generation_task.md').write_text(generation_task_text(task), encoding = 'utf-8')

	a_dir = out_dir / 'version_a'
	b_dir = out_dir / 'version_b'
	generate_candidate(client, seed, schema, a_dir, model = generation_model, log_path = log_path, stage_prefix = 'version_a')
	generate_candidate(client, seed, schema, b_dir, model = generation_model, log_path = log_path, stage_prefix = 'version_b')

	with SandboxServer(out_dir, port = port) as server:
		a_report = execute_trajectory(f'{server.base_url}/version_a/index.html', a_dir / 'trajectory.json', a_dir)
		b_report = execute_trajectory(f'{server.base_url}/version_b/index.html', b_dir / 'trajectory.json', b_dir)
		judge = judge_pair(client, task, schema, a_dir, b_dir, out_dir / 'judge_result.json', model = judge_model, log_path = log_path)

	summary = {'dashboard_dir': str(dashboard_dir), 'out_dir': str(out_dir), 'version_a': a_report, 'version_b': b_report, 'judge': judge}
	write_json(out_dir / 'pipeline_summary.json', summary)
	return summary
