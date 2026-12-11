# GALA+ 论文重实现

依据 Tian 等人在 ASE 2026 发表的 GALA+ 论文第 3 章及 Algorithm 1。论文声明实现源码未公开，仓库 `24d1329` 提供样例和补充材料。此实现和批次均标记为论文重实现。[论文全文](https://arxiv.org/html/2608.08968v1) · [上游公开仓库](https://github.com/EvanTian233/GALA-for-RCA)

## 第 3 章与代码对应

| 论文小节 | 实现 | 行为 |
| --- | --- | --- |
| §3.1.1 Coarse Metrics-based Ranking | [ranking.py](ranking.py) 的 `incident_onset()`、`metric_ranking()` 和 [bocpd.py](bocpd.py) 的 `change_points()` | 优先读取已观测告警，缺失时用多变量 Student-t BOCPD 从时序估计异常起点。RobustScorer 生成服务或 Pod 的指标排名和指标类别线索。 |
| §3.1.2 Coarse Trace-based Ranking | [ranking.py](ranking.py) 的 `strix()` | 聚合有向调用边与节点统计，计算入边延迟的 P99/P50、入出度修正的 PageRank、扣除最慢下游平均时延后的累计影响。用平滑常数 60 做 RRF。 |
| §3.1.3 Consolidation Agent and Hypothesis Fusion | [ranking.py](ranking.py) 的 `consolidate()` | LLM 融合指标和 trace 初排，保留双源、仅 trace 及仅指标三种来历。输出按置信度排序的融合候选，输入按实际上下文预算选取完整条目。 |
| §3.2 Pod-Centric Context Synthesis | [context.py](context.py) 的 `pod_metric_frame()`、`DiagnosticBundles.bundle()`、`distill_logs()` | 样本有 Pod 指标时读取实例时序，同包保留可用的服务 KPI、带边属性的一跳子图和按时间排列的去重日志。 |
| §3.3 Graph-Guided Agentic Investigation | [investigation.py](investigation.py) 的 `investigate()`、`deep_dive()`、`investigator()` | 并行执行完整 Top-`k` 分支。每个分支从种子开始，按随机无放回的一跳邻居批次调查。每次评估返回后写入共享记忆。种子达到阈值或一整批中有邻居达到阈值时停止该分支。 |
| §3.4 Evidence Synthesis | [adapter.py](adapter.py) 的 `synthesis_context()`、`diagnose_services()`、`diagnose_failure_layers_types()` | 将初始分数作为先验，要求综合 Agent 解释跨分支传播与反证，再输出最终排序和因果链。 |
| §3.4 Remediation Consolidation | [adapter.py](adapter.py) 的 `remediation_agent()` | 使用最终诊断及调查摘要生成事故报告和紧急缓解、永久修复、预防三条行动建议。 |

## 实现与数据适配

- `bookinfo`、`hipster`、`sock_shop` 用 `diagnose_services()`。依据基准的数据域约束读取指标和追踪。有可用 Pod 证据时保留 `pod_order`，将 Pod 映射到服务做基准计分。
- MDOC、MAR 用 `diagnose_failure_layers_types()`。融合排名仍以服务为图节点，Investigator 在观察一跳局部证据时同时给出故障层与类型假设。Evidence Synthesis Agent 从调查记忆直接产出层级与类型排序。采用基准判据、局部运行事件、落点、执行输出及可用的双端记录属于此数据集适配。
- §3.1.1 提到 BARO 的因果 DAG。BARO 官方公开流程由多变量 BOCPD 与 RobustScorer 组成。此实现采用该公开流程，BOCPD 使用全协方差的 Student-t 预测分布，评分沿用本仓库已有的 RCAEval BARO。资源与 KPI 类别属于候选线索，确定故障机制仍要经过调查。[BARO 官方说明](https://github.com/phamquiluan/baro#how-to-use) · [公开 RobustScorer](https://github.com/phamquiluan/baro/blob/main/baro/root_cause_analysis.py)
- 默认优先读取 `observations/alert.json`。无告警时按 BOCPD、已观测失败 span 时间的顺序选起点。两者无可用结果时保留起点未知。诊断包采用 ±600 秒项目窗口，时序保留原采样间隔，预算紧时抽样。采样窗口、逐秒采集覆盖、日志可用性随数据集变化。Mesh 没有可用跨服务边时使用实测应用执行图。
- 算法默认 `k=6`、`θ=0.6`、`b=2`。`--max-rounds` 覆盖融合、调查、综合和处置，预算不足时分支以 `round_budget` 停止并保留已完成评估。回放串行消费记录，实际调用并行执行各分支。模型和 API 配置沿用 MicroCEARCL 的对比入口。
- LLM 模式下，Phase I 候选融合和 Phase IV 最终诊断综合请求发送 `thinking_budget = --max-tokens // 2`。例如总输出预算 16384 时，请求的推理预算为 8192。该参数由模型服务执行，百炼的 `deepseek-v4.1-flash` 会忽略它。[百炼 DeepSeek 参数说明](https://help.aliyun.com/zh/model-studio/deepseek-api#参数默认值)
- 最终诊断综合发送完整调查评估和它们引用的观测，输入长度受模型服务的上下文窗口约束。MDOC 和 MAR 的最终提示从注册表生成允许的层级、规则编号和类型取值表。
- MDOC 和 MAR 的 `raw_layer_order`、`raw_fault_order` 保留校验前的候选顺序。批次结果和日志同时记录校验前后名次，指标文件中用 `raw_layer_ranking`、`raw_fault_type_ranking` 汇总校验前的排名指标。

运行时，带 `[GALA+]` 前缀的进度同时写到终端和 `output/<dataset>/GALA/batch-*.log`。可查看各阶段的开始、耗时、异常类型，以及每条调查分支的种子服务、邻居批次、置信度和停止原因。逐样本的 `*.conversation.log` 还可以按 `seed` 和 `service` 查找对应的模型请求及异常详情。

通用参数与输出见 [MicroCEARCL 对比实验](../README.microcearcl.md)。
