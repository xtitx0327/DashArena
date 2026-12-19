**English** · [简体中文](README.zh-CN.md)

# DashArena

**Can a language model build a dashboard you can actually use?**

**AAAI 2027** &nbsp; · &nbsp; Xiaotong Wang, Dazhen Deng &nbsp; · &nbsp; Zhejiang University

[Project page](https://dasharena.github.io/) · [Live demo](https://dasharena.github.io/#arena) · [Paper](paper.pdf) · [234 tasks](https://huggingface.co/datasets/xiaotongwang/DashArena) · [DashJudge-8B](https://huggingface.co/xiaotongwang/DashJudge-8B) · [Evaluation records](records/)

Where are short-term rentals concentrated in Athens? Both dashboards offer district filters. What happens when you try to explore the map?

| A · Claude Opus 4.6 | B · Grok 4.3 |
|:---:|:---:|
| [![Explore rentals by district](examples/candidate_a.png)](examples/candidate_a.png) | [![Rental overview with a district filter](examples/candidate_b.png)](examples/candidate_b.png) |

A lets you open a geography view and filter by district. In B, all seven actions returned successfully, yet the map click changed no chart or text and the console logged an error reading map regions. All three annotators and DashJudge preferred A. [Replay the Athens example](https://dasharena.github.io/#research).

## How DashArena works

We turned 234 human-authored Tableau dashboards into open-ended analysis tasks. Each model gets the data and an analytical goal, chooses a design, builds a web page and writes a sequence of actions to try. Playwright replays those actions. A judge compares two anonymous dashboards using the task, screenshots and a record of what changed.

Even successful replays deserve a closer look. In our [manual audit](records/audits/coded_audit.csv), **21 of 30** sampled dashboards that passed the execution checks still had substantial problems. One way to get a misleading result is to display zero for a group that the filter removed entirely.

## Reproduce the main results on a CPU

Run from the repository root with Python 3.11. The saved decisions are enough to fit the ranking and check agreement with people.

```bash
python -m pip install numpy scipy pillow
python verify.py
```

Across **120 tasks held out from judge training**, seven models and the original human dashboards yield 3,360 possible comparisons. Fourteen lacked evidence, 15 outputs failed to parse and six gave no winner. The remaining **3,325** decisions give these Bradley–Terry scores.

| Candidate | Score | Candidate | Score |
|---|---:|---|---:|
| GPT-5.5 | 1448.7 | DeepSeek V4 Pro | 886.5 |
| Human dashboards | 1321.3 | Gemini 3.5 Flash | 867.2 |
| GLM-5.2 | 1224.1 | Kimi K2.7 Code | 859.2 |
| Claude Opus 4.6 | 941.7 | Grok 4.3 | 451.3 |

The task-bootstrap intervals for GPT-5.5 and the human dashboards overlap. See Figure 2 in the [paper](paper.pdf) for uncertainty and head-to-head results.

## Follow a decision back to its evidence

| File | What you can study |
|---|---|
| [leaderboard.jsonl](records/leaderboard.jsonl) | 3,346 attempts with candidate order, status and parsed judgments. Join `case_id` and `candidate_a` or `candidate_b` to the dataset folders. |
| [votes.jsonl](records/votes.jsonl) | 300 anonymous votes on 100 pairs, including preference strength and usability flags. |
| [calibration.jsonl](records/calibration.jsonl) | Match `pair_id` to the votes to compare Claude, Qwen, DashJudge and the ablations in the order people saw. |
| [teacher.jsonl](records/teacher.jsonl) | Claude Opus 4.6 judgments on 300 pairs before order augmentation. |
| [test_predictions.jsonl](records/test_predictions.jsonl) | Judge responses for the 45 held-out teacher pairs. Join `id` to `judge_sft/test.jsonl`. |
| [audits](records/audits/) | Manual failure coding, interaction semantics, coverage and controls outside the proposed actions. |

Three people rated each pair. After collapsing preference strength, 99 pairs had a majority. DashJudge agreed on **79/99** with interaction evidence and **71/99** with screenshots alone.

## Run your own study

Use the records in this repository to reproduce the published scores. To train DashJudge or evaluate new dashboards, download the [public DashArena dataset](https://huggingface.co/datasets/xiaotongwang/DashArena).

For dashboard generation and replay, install `pip install openai pandas jsonschema pillow playwright` and run `python -m playwright install chromium`. Start with [generate_candidate](dasharena/model_generation.py), [execute_trajectory](dasharena/trajectory_executor.py) and the [comparison prompt](dasharena/judge_prompt.py).

To train the judge on a CUDA machine, download [judge_sft](https://huggingface.co/datasets/xiaotongwang/DashArena/tree/main/judge_sft) into `../dataset/judge_sft`, including the images. The training set contains both presentation orders for each of 255 pairs.

```bash
python -m pip install -r open_judge/requirements.txt
python -m open_judge.train_sft --data-dir ../dataset/judge_sft --output-dir outputs/adapter --max-pixels 401408
```

For inference, see the [adapter guide](https://huggingface.co/xiaotongwang/DashJudge-8B). To rerun the ranking, point `DASHARENA_DATASET` at the full dataset root and `DASHARENA_JUDGE_BASE_URL` at a local OpenAI-compatible server with log probabilities enabled. Set `DASHARENA_JUDGE_MODEL` to the served name. Run `python experiments/run_leaderboard.py` with `DASHARENA_SMOKE_LIMIT=1` for a single comparison.

## License and reuse

Project code is available under [Apache 2.0](LICENSE) and original annotations under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [notices](NOTICE.md) for the paper, third-party assets and model outputs.

## Cite DashArena

```bibtex
@misc{wang2026dasharenabenchmarkingllmsinteractive,
  title = {DashArena: Benchmarking LLMs on Interactive Analytic Dashboard Generation},
  author = {Xiaotong Wang and Dazhen Deng},
  year = {2026},
  eprint = {2608.10567},
  archivePrefix = {arXiv},
  primaryClass = {cs.AI},
  url = {https://arxiv.org/abs/2608.10567}
}
```
