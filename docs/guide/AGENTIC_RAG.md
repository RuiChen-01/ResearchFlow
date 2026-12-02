# 6.8 有界 Agentic RAG 与引用核验

> 后续状态（2026-11-27）：6.9专业子Agent契约、原生配置候选和离线工具隔离已完成，见[角色指南](COLLABORATION_CONTRACTS.md)。下一步6.10真实委派；下文保留6.8当轮链路与结果。

2026-11-27。独立 LangChain Agent 已通过真实 DeepSeek、BGE、Qdrant 与 stdio MCP 的补查和拒答案例。MCP 支持 Dense、混合检索和重排；原应用 Gateway/UI 接入、专业多 Agent 及完整 MVP 验收仍待后续子任务。

## 先理解这次增加了什么

Dense 基线只检索一次。Agentic RAG 则把首轮片段交回模型：模型判断片段是否足够，可以直接回答、拒答，或提出一次补查。程序不替模型编写答案，而是约束补查次数、参数和引用，防止无休止搜索。

```mermaid
flowchart LR
    Q[用户问题] --> M[原生 LangChain Agent]
    M --> S[search_library]
    S --> E[当前 PDF 片段与分开的检索分数]
    E --> M
    M -->|足够| A[带引用草稿]
    M -->|不足且有剩余预算| R[改写查询或调整检索范围]
    R -->|最多补查一次| S
    M -->|仍不足或停止搜索| N[明确本轮证据不足]
    A --> V[重新读取当前版本并核对页码与引句]
```

模型可以判断“还缺什么”，但判断可能出错。重排 logit 衡量查询与片段的匹配，不是答案正确率；即使引用能定位，也仍需评阅结论是否被原文支持。

## 按源码阅读

1. [rag.py](../../researchflow/retrieval/rag.py)：`run_dense_rag` 保留单次搜索基线；新增 `run_agentic_rag`，两者复用 `_run_rag` 和原生 `create_agent`。`RagBudget.awrap_model_call` 在模型调用前检查预算。没有引入第二套调度器。
2. 同一文件的工具包装器检查库范围、查询、次数和上下文。第二轮必须在收到首轮结果后的另一轮模型调用中发起；必须提供简短公开的 `retrieval_reason`，且改变规范化查询、模式或文档/版本/页码过滤。只增加 Top-K 不算改变搜索。同一响应并行两次搜索会被拒绝。
3. [server.py](../../researchflow/retrieval/server.py) 仍仅注册 `search_library`、`get_evidence`。前者新增 `mode=dense|hybrid|reranked`，默认 `dense`。补查理由属于 Agent 的本地包装参数，发送 MCP 前移除，不改变服务端证据接口的职责。
4. [evidence.py](../../researchflow/retrieval/evidence.py) 的 `LibraryTools` 统一处理库范围、查询向量、完整 chunk 上下文预算和搜索串行门控；新 `RetrievalScores` 分开保存不同分数与模型指纹。`score` 的含义由 `method` 指明，不能跨方法直接比较。
5. [search_modes.py](../../researchflow/retrieval/search_modes.py) 的 `SearchModes` 复用既有 Dense 索引、`SparseSnapshot` 和 `fuse_rankings`。两路各至多 20 个候选，RRF 合并后至多 20 个送交叉编码器。混合模式直接取 RRF 排名；重排模式通过 `Reranker` 异步上下文拥有并回收工作进程。检索前后核对当前语料快照。
6. [sparse.py](../../researchflow/retrieval/sparse.py) 增加文档、版本和物理页过滤，与 Dense 在候选阶段使用同一范围，并检查返回命中确实满足过滤条件。工具只读取并验证已有稀疏快照，缺失/过期时明确失败，不自动建库。
7. `verify_draft` 对两轮检索取得的证据取并集，只接受本轮取得的证据 ID，再调用 `get_evidence` 核对当前 chunk、版本、Embedding profile、物理页和连续引句/候选索引。引用程序检查与语义评阅分开，返回 `claim_support_verified=false`。

## 可执行预算

| 项目 | Dense 基线 | Agentic |
|---|---|---|
| 搜索次数 | 1 | 1–2 |
| 模型调用上限 | 3 | 4 |
| Agent 工具调用上限 | 3 | 5 |
| 回答后验证读取上限 | 6，独立计数 | 6，独立计数 |
| 每轮搜索返回 | 最多 5 块，清洗正文 6000 字符 | 相同 |
| 两轮唯一片段正文合计 | 单轮最多 6000 字符 | 最多 12000 字符 / 10 块 |
| 每次 Agent 工具结构化响应 | 紧凑序列化最多 128000 字节 | 相同 |
| 整体默认/允许上限 | 180 / 240 秒 | 300 / 600 秒 |

生产独立 MCP 单次工具时限 120 秒，搜索门控等待包含在内；超时会取消执行，重排子进程由上下文关闭。真实脚本沿用 DeerFlow `create_chat_model('deepseek-flash', thinking_enabled=False, attach_tracing=False)`：单请求 60 秒，`max_retries=0`，`max_tokens=2048`。没有新增模型、依赖、服务或修改真实配置。

## 真实验证与可追溯证据

语料仍为 arXiv `1706.03762v7` 的 1 份 PDF、56 块。正向案例显式要求首轮只查物理第 1 页的 Dense 结果，若缺原因证据，再改写英文查询、取消页码过滤并使用重排。这是**受控首轮范围限制案例**，用于验证真实补查链路；不当作自然任务上的自主规划能力或检索质量提升实验。

最终 `live-2`：

| 案例 | 观察结果 | 模型 / 搜索 / 验证读取 | 实际用量 |
|---|---|---|---|
| 为什么注意力点积除以 √d_k | 首轮缺原因，第二轮记录补查理由、改写查询并重排；answered，引用物理第 4 页 | 3 / 2 / 1 | input 53739 + output 422 = 54161 Tokens |
| 2026 年 DeepSeek-V4 API 价格 | 模型选择 hybrid，检索一次后 insufficient_evidence，没有猜测价格 | 2 / 1 / 0 | input 33083 + output 223 = 33306 Tokens |

用量来自完成响应的 `AIMessage.usage_metadata`，仅对应最终两例；首轮 `live-1` 的用量另存，未计入此表。两案分别观测约 45.26 / 2.79 秒，包含不同冷/热状态和输入，且全量回归并行运行，不作为性能比较。

其他实际检查：hybrid 物理第 4 页过滤成功；不存在文档返回 `no_evidence`；错页、伪造引句、未知证据 ID 被引用检查拦截；真实 MCP 接受正确版本，拒绝伪造版本。Dense 日志 SHA 与此前一致，Dense/Sparse 均保持 56 点。模型与 MCP 生命周期关闭后未发现对应遗留进程。

逐次收到的工具结构化响应立即保存在 `<LOCAL_DATA_ROOT>/6.8-validation/live-2/wire-*.json`，包含原文与候选引句；这不是网络字节级抓包。仓库保留摘要、查询、公开补查理由、ID/页码/分数、哈希和源码快照，全文、模型权重和数据库留在 D 盘。8 份响应哈希与最终 schema 均核对通过；`live-1` 作为补充边界检查前的历史运行保留。

人工语义评阅继续待办，不设置自动“人工分”，不声明 Recall/MRR/nDCG 或回答质量提升。

## 测试与复现

从 `<REPOSITORY_ROOT>` 根目录执行：

```powershell
$env:UV_CACHE_DIR='<LOCAL_CACHE_ROOT>/uv'
$env:TEMP='<LOCAL_TEMP_ROOT>'
$env:TMP='<LOCAL_TEMP_ROOT>'
uv run --no-sync --project backend -m pytest researchflow/tests -q -p no:cacheprovider
```

本轮最终聚焦 94 passed（9.80 秒），全量 797 passed（60.39 秒），比 6.7 增加 19 例；7 个改动 Python 文件 Ruff lint / format 检查通过。边界测试使用合成数据，真实案例单列，二者不混作真实质量测评。

[live_probe.py](../researchflow/evidence/stage-6.8-live-2026-11-27/live_probe.py) 可从仓库根通过 `uv run --no-sync --project backend python` 执行，传入 `--label` 和未使用的输出名称。它使用既有 DeepSeek 环境变量和本地模型，创建 D 盘结果目录，要求既有 Dense/Sparse 快照和本机 Qdrant。独立 MCP 入口仍为 `-m researchflow.retrieval.server`，尚未注册到原应用。

[验收记录](../researchflow/evidence/stage-6.8-live-2026-11-27/validation.json)、[最终真实轨迹](../researchflow/evidence/stage-6.8-live-2026-11-27/live-summary-live-2.json)、[运行一致性](../researchflow/evidence/stage-6.8-live-2026-11-27/final-runtime.json)。既有上游测试失败与 websockets 依赖冲突继续保留，未扩大为上游全部 CI 通过。

下一步仅 6.9：专业子 Agent 契约与工具范围。本轮不开展该实现。理解检查：为什么补查前必须明确“首轮还缺什么证据”，而不能只把同一个查询重复执行一次？
