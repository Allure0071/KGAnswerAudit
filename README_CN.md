![KGAnswerAudit](assets/header.svg)

<div align="center">

[English](README.md) · **简体中文**

[模型卡](MODEL_CARD.md) · [实验结果](RESULTS.md) · [复现步骤](reproduction/v2/README.md) · [架构](ARCHITECTURE.md) · [文档](docs/README.md)

</div>

# 映迹 V2 · 多跳电影问答与答案完整性评估

一份有证据的电影名单仍可能漏答。系统逐项展示原始事实，标明搜索是否结束，并允许在相同图上比较 BFS、启发式搜索、UCT 和带遗传先验的蒙特卡洛树搜索。

## 快速运行

在仓库根目录的独立 Python 环境执行以下命令。

```bash
python -m pip install -e .
python -m uvicorn v2.app:app --host 127.0.0.1 --port 8778
```

打开[本地页面](http://127.0.0.1:8778/)。默认使用合成教学图和轻量规则，无需下载模型。先选择同导演作品，再把读边预算改为 100，查看新增答案。切换到缺边图，比较搜索队列清空后的名单。实验页始终显示真实数据的离线汇总。

[完整复现说明](reproduction/v2/README.md)包含 MetaQA、BRINK-family、CUDA 训练和本地 Ollama 配置。增强模式以多语种 E5 召回候选，默认由 Qwen3.5-9B 选择关系链，也可切换 Gemma 4 12B、Qwen3-8B 或仅用 E5。界面优先处理已知模板和唯一合法候选。模型只能选择关系链，答案来自图谱。

## 实验结果

主测试集含 2,000 个不同起点。官方回译问题在相同 30 次总读边预算内，使用候选回退后完整命中率由 59.95% 提高至 70.55%。给定正确链，在五个约 10% 缺边的快照上，10 次预算下的优先搜索比 BFS 多答全 3.10 个百分点，固定启发式与遗传权重持平。

下表来自另外 1,000 道起点独立的回译题。三种模型共用开发集确定的候选配置，在原图上最多读 30 条边。旧版 36 类直接选择的 Qwen3 结果[单独保留](reproduction/v2/ntm.json)。

| 模型 | 首选准确率 | 完整命中率 | 平均读边 |
|---|---:|---:|---:|
| 同配置不重排 | 90.40% | 72.30% | 13.58 |
| Qwen3.5-9B | 82.40% | 65.80% | 13.21 |
| Gemma 4 12B | 90.80% | 72.90% | 13.44 |
| Qwen3-8B | 63.40% | 56.40% | 12.91 |

[详细结果](RESULTS.md) · [数据边界](AVAILABILITY.md) · [测试](tests) · [第一版快照](https://github.com/Allure0071/KGAnswerAudit/tree/v1.0.1)

运行 `python -m unittest discover -s tests -v` 检查基本功能。原始问题、模型权重和私人提交材料均不随代码分发。
