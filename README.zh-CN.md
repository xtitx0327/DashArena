[English](README.md) · **简体中文**

# DashArena

**大模型做出的仪表盘，真能用来分析数据吗？**

**AAAI 2027** &nbsp; · &nbsp; Xiaotong Wang, Dazhen Deng &nbsp; · &nbsp; Zhejiang University

[项目主页](https://dasharena.github.io/) · [互动体验](https://dasharena.github.io/#arena) · [论文](paper.pdf) · [234 个任务](https://huggingface.co/datasets/xiaotongwang/DashArena) · [DashJudge-8B](https://huggingface.co/xiaotongwang/DashJudge-8B) · [评测记录](records/)

在雅典寻找短租房源时，你想知道各区的房价和房源分布。两个仪表盘都有地区筛选器，但点击地图后会发生什么？

| A · Claude Opus 4.6 | B · Grok 4.3 |
|:---:|:---:|
| [![按区查看房源](examples/candidate_a.png)](examples/candidate_a.png) | [![地区筛选后的房源概览](examples/candidate_b.png)](examples/candidate_b.png) |

A 可以切换到地理视图，再按区筛选。B 的七步操作都报告执行成功，但点击地图时图表和文字没有变化，控制台还记录了地图区域读取错误。三名标注者和 DashJudge 都选择了 A。[查看雅典案例的交互回放](https://dasharena.github.io/#research)。

## 我们怎么评测

我们从 234 个由人设计的 Tableau 仪表盘中提炼出开放式分析任务。模型拿到数据和分析目标后，自行决定如何组织图表、编写网页，再写出一组操作步骤。Playwright 在浏览器里逐步回放，记录每一步改变了什么。评判模型结合任务、截图和执行记录，比较两个匿名作品。

回放顺利，分析结果也可能有问题。我们从通过执行检查的作品中抽取了 30 个做[人工审查](records/audits/coded_audit.csv)，其中 **21 个**仍有实质性缺陷。例如，筛选后某一组已从数据中消失，图表却把这一组的值显示为零。

## 用 CPU 复算主要结果

在仓库根目录使用 Python 3.11 运行以下命令。仓库里的评判记录足够复算排名和人机一致率。

```bash
python -m pip install numpy scipy pillow
python verify.py
```

在评判模型训练时未见过的 **120 个任务**上，七个模型和人类原作共构成 3,360 组比较。其中 14 组证据不足，15 次输出无法解析，6 次没有分出胜负。其余 **3,325 次**判断得到以下 Bradley–Terry 分数。

| 参评方 | 得分 | 参评方 | 得分 |
|---|---:|---|---:|
| GPT-5.5 | 1448.7 | DeepSeek V4 Pro | 886.5 |
| 人类原作 | 1321.3 | Gemini 3.5 Flash | 867.2 |
| GLM-5.2 | 1224.1 | Kimi K2.7 Code | 859.2 |
| Claude Opus 4.6 | 941.7 | Grok 4.3 | 451.3 |

按任务重采样后，GPT-5.5 与人类原作的置信区间有重叠。[论文](paper.pdf)图 2 给出了区间和两两交手结果。

## 从一个判断追溯到原始证据

| 文件 | 可以研究什么 |
|---|---|
| [leaderboard.jsonl](records/leaderboard.jsonl) | 3,346 次评判的展示顺序、状态和解析结果。用 `case_id` 和 `candidate_a` 或 `candidate_b` 找到数据集里的作品。 |
| [votes.jsonl](records/votes.jsonl) | 100 对作品的 300 张匿名选票，保留偏好强度和可用性标记。 |
| [calibration.jsonl](records/calibration.jsonl) | 按 `pair_id` 关联选票，在相同展示顺序下比较 Claude、Qwen、DashJudge 和各组消融实验。 |
| [teacher.jsonl](records/teacher.jsonl) | Claude Opus 4.6 对 300 对作品的判断和理由，保留交换顺序前的版本。 |
| [test_predictions.jsonl](records/test_predictions.jsonl) | 45 对留出样本上的模型回答，按 `id` 关联 `judge_sft/test.jsonl`。 |
| [audits](records/audits/) | 人工缺陷分类、交互语义、操作覆盖率和模型未主动测试的控件。 |

每对作品由三人独立评判。合并同方向的偏好强度后，99 对形成多数意见。只给截图时，DashJudge 有 **71 对**与多数意见一致。加入交互证据后，一致的数量增加到 **79 对**。

## 开展自己的实验

使用本仓库的评测记录即可复算论文分数。训练 DashJudge 或评测新仪表盘时，可直接下载[公开的 DashArena 数据集](https://huggingface.co/datasets/xiaotongwang/DashArena)。

生成和回放仪表盘需要先运行 `pip install openai pandas jsonschema pillow playwright` 和 `python -m playwright install chromium`。建议从[生成作品](dasharena/model_generation.py)、[回放操作](dasharena/trajectory_executor.py)和[构造评判提示](dasharena/judge_prompt.py)三个入口读起。

训练评判模型时，将 [judge_sft](https://huggingface.co/datasets/xiaotongwang/DashArena/tree/main/judge_sft) 连同图片下载到 `../dataset/judge_sft`，在 CUDA 环境运行以下命令。训练集包含 255 对作品的两种展示顺序。

```bash
python -m pip install -r open_judge/requirements.txt
python -m open_judge.train_sft --data-dir ../dataset/judge_sft --output-dir outputs/adapter --max-pixels 401408
```

推理步骤见[模型卡](https://huggingface.co/xiaotongwang/DashJudge-8B)。如需重新评测排行榜，将 `DASHARENA_DATASET` 指向完整数据集根目录，`DASHARENA_JUDGE_BASE_URL` 指向支持输出对数概率的本地 OpenAI 兼容服务，`DASHARENA_JUDGE_MODEL` 设为服务中的模型名。设置 `DASHARENA_SMOKE_LIMIT=1` 后运行 `python experiments/run_leaderboard.py`，即可先试一对。

## 许可与使用

本项目代码采用 [Apache 2.0](LICENSE)，原创标注采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。论文、第三方依赖、原始材料和模型输出的使用范围见[说明](NOTICE.md)。

## 引用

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
