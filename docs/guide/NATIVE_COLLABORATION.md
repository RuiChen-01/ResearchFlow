# 6.10 原生委派、并行回传与失败处理

2026-11-27。ResearchFlow 已在 DeerFlow 原生 SDK 路径中完成两个专业子 Agent 的真实委派、并行、回传、Lead 汇总和引用再核验；故障、超时、取消案例均返回部分完成。未接入 Gateway/UI，完整 MVP 与质量评测仍未验收。取消案例存在 Windows 管道析构警告，详见末节。

## 为什么白名单还不够

提示词指导模型选择，白名单决定实际可调用的工具；中间件加入工具后还需复核。6.9 验证了这层配置。6.10 进一步检查执行事实：谁发起任务、哪个原生执行 ID 承担任务、实际调用什么工具、何时结束，以及回传是否通过证据契约。原生 completed 表示执行结束，不能替代报告验收。

```mermaid
flowchart TD
    U[研究问题] --> L[create_deerflow_agent：Lead]
    L --> C[科研任务边界检查]
    C --> T[原生 task / SubagentRuntime]
    T --> A[文献 SubagentExecutor]
    T --> B[全文 SubagentExecutor]
    A --> M[真实 Academic MCP]
    B --> P[真实 PDF MCP / BGE / Qdrant]
    M --> I[MCP interceptor：范围、预算、响应捕获]
    P --> I
    I --> V[结构化报告与工具快照验收]
    V --> L
    L --> S[题录来源与正文答案分开汇总]
    S --> R[verify_draft：重新读取当前正文证据]
```

调度、隔离事件循环、容量和终态仍由 DeerFlow 负责；新增模块没有实现另一套任务调度器。

## 从真实源码跟一次委派

1. [agents/factory.py](../../backend/packages/harness/deerflow/agents/factory.py) 的 `create_deerflow_agent` 是原生 SDK 工厂。打开 `RuntimeFeatures.subagent` 并提供 [SubagentRuntime](../../backend/packages/harness/deerflow/subagents/runtime.py)，工厂注入绑定该配置/容量的 `task` 及原生委派限额中间件。
2. [task_tool.py](../../backend/packages/harness/deerflow/tools/builtins/task_tool.py) 校验角色、取原生配置、组装工具，再调用 `SubagentExecutor.execute_async`。提供者 tool-call ID 和服务器生成的 execution ID 是两个字段，不能混用。
3. [executor.py](../../backend/packages/harness/deerflow/subagents/executor.py) 在原生隔离事件循环执行两个角色，维护 `SubagentResult` 的 started_at、completed_at、status、实际模型消息与用量记录。父级 `task` 等待终态并返回原生 `Command/ToolMessage`。
4. [mcp/interceptors.py](../../backend/packages/harness/deerflow/mcp/interceptors.py) 支持 `mcpInterceptors` 扩展；本轮在独立进程临时配置中注册科研检查器。它读取运行时的原生任务上下文，对实际 server/raw tool name、库、过滤与预算检查，再调用原来的 MCP handler。
5. 新增 [collaboration/runtime.py](../../researchflow/collaboration/runtime.py) 的 `ResearchSession` 保存实际执行对象与工具响应；`LeadControl` 在原生委派前验证任务，在回传后调用既有 `validate_report`。原生 ToolMessage 的终态元数据保留，模型可见内容另列领域验收状态，避免把 native completed 当作内容通过。
6. `run_native_research` 用同一个原生图接收两个结果并汇总。最终 `Synthesis` 通过后，复用 6.8 的 `verify_draft` 和真实 `get_evidence` 再读取当前版本、页码、引句；不是只核对早先缓存的片段。

MCP 还要求服务端拥有线程代次。独立 runner 参照 [client.py](../../backend/packages/harness/deerflow/client.py) 的新线程做法，生成新的 thread ID/incarnation，并同时绑定 context 和 metadata；[mcp_scope.py](../../backend/packages/harness/deerflow/mcp_scope.py) 的检查保持启用。没有冒用现有用户线程，也没有把该 SDK 线程声称为 Gateway 持久化线程。

## 自主实现与执行边界

[collaboration/control.py](../../researchflow/collaboration/control.py)：

- `TaskBoundary`：仅接纳两个不同专业角色，验证任务 request/subtask 标识及库范围；每子级最多 4 次经过检查的 MCP 操作。题录检索 Top-K 不超过任务 max_papers；全文最多 2 次搜索，禁止重复规范化查询、越库或移除任务硬过滤，只允许回查已取得的证据。
- `Synthesis`：题录 ID 只进入 metadata_evidence_ids；`answer` 只允许 `ev_` 正文引用和物理页码。未完成必须列 gaps，一项失败不能声称整体 completed。claim_support_verified 恒为 false。
- `parse_document`：接受单个 JSON 对象或完整包住它的一层 JSON 围栏；不从解释性文字中抽取 JSON，不重写事实，不放宽 schema/引句检查。
- `sum_usage`、`overlap_seconds`：用不同层级的完成模型记录统计用量，用原生实际起止时间求重叠；缺失用量保留 null。

`LeadControl` 最多 4 次模型调用，原生每子级 max_turns=4，SDK 重试关闭；单请求 60 秒、输出上限 3072 Tokens。两个角色共享原生 max_running=2、max_queued=0、max_total_per_run=2；整体默认 480 秒、允许上限 600 秒。子级角色 JSON、搜索参数、片段数量和上下文仍受既有契约限制；全文两轮唯一正文最多 12000 字符，返回后验证读取至多 6 次另计。模型/SDK内部耗时与取消清理耗时不能用 max_turns 推断。

输入采用隔离上下文，Lead 仅能发起原生 task，不允许额外模型选择、snapshot 历史或文件验收条件。实际 MCP 目录发现并验证了四个工具名；两个专业角色分别只获得 Academic/PDF 两项工具。查询与 PDF 内容作为数据处理。

本轮只为每个独立 runner 进程创建 D 盘 extensions.json / home，使用 DEER_FLOW_EXTENSIONS_CONFIG_PATH；原配置、依赖和上游代码保持。DeepSeek 继续由已有模型工厂读取环境凭证；没有打印/存储完整模型配置。没有安装新模型、依赖或服务。

## 真实记录与标识来源

最终四例均调用配置中的真实 DeepSeek；正常子任务使用真实 arXiv API 与已持久化正文库。故障例分别采用临时的不可解析模型名、原生 2 秒超时、原生 execution ID 取消，全部限定在独立进程。

| 案例 | 实际原生终态 | Lead 结果 | 重叠秒数 | 模型报告用量 |
|---|---|---|---|---|
| positive-5 | completed / completed | completed；正文引用物理第4页并通过当前读取核验 | 5.434993 | 24773 Tokens |
| failure-1 | failed / completed | partial，保留题录并说明全文执行失败 | 0 | null：失败分支没有完整用量 |
| timeout-1 | completed / timed_out | partial，保留题录并说明超时 | 2.024765 | null：不能把缺失视为0 |
| cancel-1 | cancelled / completed | partial，保留题录并说明受控取消 | 3.091786 | 19983 Tokens，完成响应的已报告用量 |

正常例问题指定 1706.03762v7 题录与缩放点积注意力原因，英文 Dense 首查/Top3、单条短答案和 quote_index 是明确的冒烟约束。它证明真实委派、并行与引用链路，不是自由研究规划或检索质量实验。其他三例的“通过”指故障处理断言成立，研究结果本身仍是 partial。

原生时间区间显示至少一次真实重叠，而不是从总耗时猜测。正常例总观测约 38.21 秒；缓存、冷启动、提示和预算与旧基线不同，不据此声称并行更快或更省 Token，也不与 6.6/6.8 直接计算降幅。

用量为 Lead 完成 AIMessage + 每个原生子级 collector 各一次；不把主级聚合、流式分片、工具消息中的重复快照再次相加。子级 source_run_id 去重检查通过。失败/超时缺失用量时，总量为 null；已完成部分的小计另存，不能当完整费用。前四次失败调试运行未并入本表，不能将此表声称为整个开发过程用量。

四例共 8 个不同原生执行 ID，保存 provider tool-call ID 对应关系、原生 trace ID、起止时间、终态、模型用量记录。root_run_id 是 runner 提供且实际传入 LangGraph 的 UUID；独立 SDK 没有 Gateway run 行。子级图根 run_id 接口未暴露，保留 null；collector 的模型调用 source_run_id 不能冒充子级图 ID。

逐次 MCP 结构化响应、Lead 模型输出和完整子报告留在 `<LOCAL_DATA_ROOT>/6.10-validation/<label>/`。仓库只保存摘要、ID、哈希、源码/runner 与失败说明，不含论文全文、权重或数据库。最终 6 份工具响应哈希/契约可复核；Dense/Sparse 均保持56点，索引日志 SHA 未变。

## 失败调试与尚存问题

前四次正常案例尝试都未计为验收成功：

1. positive-1：SDK 没有绑定线程代次，MCP 拒绝执行；按原生 Client 做法修正，没有关闭检查。
2. positive-2：两子级报告通过，Lead 汇总遇 ValidationError；该轮没有保存完整 Lead 原答，具体字段未知，不事后编造原因。
3. positive-3：全文报告带围栏而被拒绝。保存原件后离线去掉完整围栏重验，仍被严格引句检查拒绝（report_citation_quote）。后续明确使用程序候选 quote_index。
4. positive-4：两子级通过，Lead 将 meta_ 题录 ID 放入 PDF citation 并伪造题录页码，被 schema 拦截。随后明确两种证据的汇总位置；原检查未放宽。

最终正常例和三种故障处理断言通过，原生 execution_cleanup_done 均 true，MCP pool 关闭后没有匹配的 MCP/模型遗留进程。但 cancel-1 的 stderr 存在 Windows BaseSubprocessTransport / Proactor 管道析构异常（I/O operation on closed pipe）。独立 BGE 工作进程取消未复现该警告，当前证据不足以确定根因；**警告未根治，作为后续生命周期排查项保留**，不能声称所有取消路径清理无告警。未通过修改上游依赖或隐藏 stderr 处理它。

人工语义评阅、完整语料、RAG/协作质量指标仍 pending。原有上游失败与 websockets 冲突继续保留；本轮通过范围是 ResearchFlow 回归及上述 SDK 场景，非上游全部 CI 或完整 MVP。

## 复现与验收

从 `<REPOSITORY_ROOT>` 根目录，沿用 uv 环境：

```powershell
$env:UV_CACHE_DIR='<LOCAL_CACHE_ROOT>/uv'
$env:TEMP='<LOCAL_TEMP_ROOT>'
$env:TMP='<LOCAL_TEMP_ROOT>'
uv run --no-sync --project backend -m pytest researchflow/tests -q -p no:cacheprovider
uv run --no-sync --project backend python docs/researchflow/evidence/stage-6.10-native-2026-11-27/live_probe.py --case positive --label demo-native-unique
```

真实脚本要求既有 DeepSeek 凭证、arXiv 可达、本机 Qdrant 和现有 PDF/BGE 资产；输出 label 必须未使用。case 另支持 failure、timeout、cancel，均使用新进程自己的临时配置。

最终 63 项定向测试通过（18.20 秒）；全量 860 passed（73.23 秒），比 6.9 增加16例；3个改动 Python 文件 Ruff lint/format通过。合成边界/终态测试与真实模型场景分别留证。

[验收记录](../researchflow/evidence/stage-6.10-native-2026-11-27/validation.json)、[四例与运行一致性](../researchflow/evidence/stage-6.10-native-2026-11-27/final-runtime.json)、[取消警告原件](../researchflow/evidence/stage-6.10-native-2026-11-27/cancel-1-stderr.log)。本轮止于6.10 SDK最小范围；下一步6.11评测，6.12才是原应用综合演示。理解检查：为什么应使用原生子任务起止区间证明并行，而不能只看总耗时缩短？
