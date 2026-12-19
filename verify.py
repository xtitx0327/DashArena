import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from open_judge.prepare_dataset import normalize_preference

ROOT = Path(__file__).resolve().parent / 'records'
NAMES = ['human_baseline', 'claude-opus-4-6', 'deepseek-v4-pro', 'gemini-3.5-flash',
         'glm-5.2', 'gpt-5.5', 'grok-4.3', 'kimi-k2.7-code']


def read(name: str) -> list[dict]:
    return [json.loads(line) for line in (ROOT / f'{name}.jsonl').read_text(encoding = 'utf-8').splitlines()]


def training_tasks() -> set[str]:
    test_ids = {x['id'].rsplit('__', 1)[-1] for x in read('test_predictions')}
    return {x['case_id'] for x in read('teacher') if x['pair_id'] not in test_ids}


def agreement() -> None:
    votes = defaultdict(Counter)
    labels = {'a': 'A is better', 'b': 'B is better', 'tie': "it's a tie"}
    for vote in read('votes'):
        votes[vote['pair_id']][labels[vote['preference'].split('_')[0]]] += 1
    pairs = read('calibration')
    assert len(votes) == len(pairs) == 100 and all(v.total() == 3 for v in votes.values())
    majority = {k: max(v, key = v.get) for k, v in votes.items() if max(v.values()) >= 2}
    for key in ['qwen', 'screenshots', 'claude', 'dashjudge', 'no_swap', 'scale25', 'scale50']:
        correct = sum(row[key].get('preference') == majority[row['pair_id']]
                      for row in pairs if row['pair_id'] in majority)
        print(f'{key:16} {correct}/{len(majority)}  {correct / len(majority):.1%}')
    test = read('test_predictions')
    seen = training_tasks()
    unseen = [x for x in pairs if x['case_id'] not in seen and x['pair_id'] in majority]
    matches = sum(x['dashjudge']['preference'] == majority[x['pair_id']] for x in unseen)
    print(f'Unseen tasks     {matches}/{len(unseen)}')
    score = sum(normalize_preference(json.loads(x['prediction'])['preference']) == x['label'] for x in test)
    print(f'Teacher holdout  {score}/{len(test)}')


def ranking() -> None:
    rows = read('leaderboard')
    valid = [x for x in rows if x['status'] == 'ok' and x['preference'] in ('A is better', 'B is better')]
    assert training_tasks().isdisjoint(x['case_id'] for x in rows)
    print(f"{len({x['case_id'] for x in rows})} tasks, {len(valid)} directional decisions from {len(rows)} attempts")
    design = np.eye(len(NAMES))
    x = np.array([design[NAMES.index(r['candidate_a'])] - design[NAMES.index(r['candidate_b'])] for r in valid])[:, :-1]
    y = np.array([r['preference'] == 'A is better' for r in valid], dtype = float)

    def objective(w: np.ndarray) -> tuple[float, np.ndarray]:
        z = x @ w
        return np.logaddexp(0, z).sum() - y @ z + 0.001 * (w @ w), x.T @ (expit(z) - y) + 0.002 * w

    theta = np.r_[minimize(objective, np.zeros(len(NAMES) - 1), jac = True, method = 'BFGS').x, 0.]
    scores = 1000 + 400 * (theta - theta.mean())
    for i in np.argsort(-scores):
        print(f'{NAMES[i]:22} {scores[i]:7.1f}')


if __name__ == '__main__':
    agreement()
    ranking()
