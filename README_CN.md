![KGAnswerAudit](assets/header.svg)

<div align="center">

[English](README.md) · **简体中文**

[模型卡](MODEL_CARD.md) · [实验结果](RESULTS.md) · [复现步骤](reproduction/README.md) · [架构](ARCHITECTURE.md) · [文档](docs/README.md)

</div>

# 电影知识图谱问答中的答案完整性评估

每部电影都能找到对应证据，名单仍然可能漏项。映迹把未访问的搜索分支和当前图谱中已经缺失的事实分开统计，支持断点续搜、逐项核查证据和离线参考对照。

| 实验条件 | 结果 | 含义 |
| --- | --- | --- |
| 最多读 30 条边 | 续搜完整命中率 50.25%，重启 47.74% | 保留进度可减少重复访问 |
| 80% 常规回答覆盖率 | 完整模型风险 27.34%，基础结构 27.54% | 配对区间跨零，增益未获确认 |
| 高风险结果提示展示与直接拒绝 | 展示召回率 69.13% 与 60.41% | 两者常规回答集合一致 |

上述数据来自已核验关系链、2,000 道筛选后的 MetaQA 问题及 5 个随机缺边 10% 的快照。只支持限定模板，自由改写测试结果见[结果页](RESULTS.md)。

## 快速运行

在仓库根目录执行以下命令，建议使用独立 Python 环境。

```bash
python -m pip install -e .
python -m uvicorn kgaudit.server:app --host 127.0.0.1 --port 8764
```

访问[本机问答页](http://127.0.0.1:8764)。默认使用合成教学图，实验分析页展示已保存的真实实验汇总。使用真实数据前请按[复现指南](reproduction/README.md)配置 MetaQA。执行 `python -m unittest discover -s tests -v` 可核验核心逻辑。

[数据范围](AVAILABILITY.md) · [更新记录](CHANGELOG.md) · [贡献说明](CONTRIBUTING.md) · [安全说明](SECURITY.md) · [后续工作](ROADMAP.md)
