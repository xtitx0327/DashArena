from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from open_judge.prepare_dataset import normalize_preference


PREFERENCE_RE = re.compile(r'["\']preference["\']\s*:\s*["\'](A is better|B is better|it["\']?s a tie)["\']', re.IGNORECASE)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
	return [json.loads(line) for line in path.read_text(encoding = 'utf-8').splitlines() if line.strip()]


def parse_prediction(text: str) -> str | None:
	try:
		data = json.loads(text)
		return normalize_preference(data.get('preference'))
	except Exception:
		match = PREFERENCE_RE.search(text)
		return normalize_preference(match.group(1) if match else text)


def main() -> None:
	parser = argparse.ArgumentParser()
	parser.add_argument('--data-dir', required = True)
	parser.add_argument('--split', default = 'test')
	parser.add_argument('--pred-file', required = True)
	args = parser.parse_args()

	data_dir = Path(args.data_dir).resolve()
	gold = {row['id']: row for row in read_jsonl(data_dir / f'{args.split}.jsonl')}
	preds = read_jsonl(Path(args.pred_file))
	total = 0
	correct = 0
	non_tie_total = 0
	non_tie_correct = 0
	confusion: dict[str, Counter[str]] = defaultdict(Counter)
	for pred in preds:
		row = gold.get(pred['id'])
		if not row:
			continue
		label = row['label']
		parsed = parse_prediction(str(pred.get('prediction') or ''))
		total += 1
		correct += int(parsed == label)
		if label != "it's a tie":
			non_tie_total += 1
			non_tie_correct += int(parsed == label)
		confusion[label][str(parsed)] += 1
	result: dict[str, Any] = {
		'total': total,
		'accuracy': correct / total if total else 0,
		'non_tie_total': non_tie_total,
		'non_tie_accuracy': non_tie_correct / non_tie_total if non_tie_total else 0,
		'confusion': {key: dict(value) for key, value in confusion.items()}
	}
	print(json.dumps(result, ensure_ascii = False, indent = 2))


if __name__ == '__main__':
	main()
