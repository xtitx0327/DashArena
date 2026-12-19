from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jsonschema


SCHEMA_PATH = Path(__file__).resolve().parent / 'schemas' / 'interaction_trajectory.schema.json'


def load_schema() -> dict[str, Any]:
	return json.loads(SCHEMA_PATH.read_text(encoding = 'utf-8'))


def validate_trajectory(trajectory: dict[str, Any]) -> None:
	jsonschema.validate(instance = trajectory, schema = load_schema())


def validate_current_trajectory(trajectory: dict[str, Any]) -> None:
	validate_trajectory(trajectory)
