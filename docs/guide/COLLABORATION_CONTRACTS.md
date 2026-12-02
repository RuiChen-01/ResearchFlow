# 6.9 专业子 Agent 契约与工具范围

> 后续状态（2026-11-27）：6.10原生SDK真实并行、回传/汇总及故障/超时/取消场景已验收，见[原生协作指南](NATIVE_COLLABORATION.md)；Windows取消管道告警保留。下文是6.9配置/契约的当轮记录。

2026-11-27。本轮完成三种角色的配置候选、输入输出契约和离线工具隔离验证。未修改原应用配置、注册新 MCP、执行真实委派或请求模型。真实并行、运行标识、故障/取消与汇总留到 6.10。

## 从职责到工程边界

补查前明确“缺什么证据”，有助于选择查询和停止条件。多 Agent 中也一样：Lead 要给子任务明确问题和范围，子 Agent 回传可核对的数据，Lead 再处理缺失和冲突。只有角色提示词，无法限制工具权限或证明任务完成。

```mermaid
flowchart TD
    L[Lead：分解、委派、汇总] -->|LiteratureTask| M[文献检索角色]
    L -->|FullTextTask| T[全文证据角色]
    M --> A[Academic MCP：题录与摘要]
    T --> P[PDF MCP：正文、chunk、物理页]
    A --> MR[LiteratureReport]
    P --> TR[FullTextReport]
    MR --> V[宿主校验任务与已观测证据]
    TR --> V
    V --> L
```

图描述配置目标。该链路的真实运行证据将在 6.10 采集，本轮检查的是配置、数据和工具策略。

| 角色 | 配置与任务范围 | 回传边界 |
|---|---|---|
| researchflow-lead | 仅允许委派下列两类子 Agent，使用宿主内置工具及已获授权 MCP 目录 | 分解任务、记录缺失与冲突、汇总来源；原生状态和用量由宿主提供 |
| researchflow-literature | Academic 两工具；最多筛选 5 篇 | 题录/摘要，不声称读过 PDF；每个 Paper 必须匹配已提供工具快照 |
| researchflow-fulltext | PDF 两工具；指定 library 和可选文档/版本/物理页 | 已观测 evidence ID、引用页码与原文，拒绝越库/越过滤范围 |

## 先读原生源码

1. [subagents/config.py](../../backend/packages/harness/deerflow/subagents/config.py)：`SubagentConfig.tools=None` 表示继承全部，显式列表才是白名单；`skills=[]` 关闭 Skill 发现。Skill 中的 allowed-tools 不能替代工具权限。
2. [subagents/registry.py](../../backend/packages/harness/deerflow/subagents/registry.py)：`get_subagent_config` 将 `CustomSubagentConfig` 转成原生配置。支持传入独立 `SubagentsAppConfig`，无需修改真实 config.yaml 或内置注册表。
3. [tools/builtins/task_tool.py](../../backend/packages/harness/deerflow/tools/builtins/task_tool.py)：原生 `task` 检查 allowed_subagents，取得角色配置；子级继承父级 tool_groups 和 MCP 安装选择，再组装可用工具并创建 `SubagentExecutor`。
4. [subagents/executor.py](../../backend/packages/harness/deerflow/subagents/executor.py)：构造器调用 `_filter_tools` 筛选继承工具；`_create_agent` 对中间件声明工具应用相同策略，在最终 `create_agent` 前再次审计。
5. [tool_declarations.py](../../backend/packages/harness/deerflow/agents/middlewares/tool_declarations.py)：`apply_declared_tool_policy` 建立不修改共享对象的工具视图；`verify_subagent_tool_policy` 检查最终显式工具和中间件声明，避免后装配工具绕过白名单。
6. [lead_agent/agent.py](../../backend/packages/harness/deerflow/agents/lead_agent/agent.py) 与 [agents_config.py](../../backend/packages/harness/deerflow/config/agents_config.py)：Lead 使用原生自定义 Agent 配置的 allowed_subagents；该字段限制可委派角色，不能等同“Lead 仅有 task 一个工具”。

配置候选保留 `lead.mcp_plugins=null`，因为子 Agent 继承父级 MCP 范围，父级若设置 `[]`，子级也无法取得检索工具。候选 `tool_groups=[]` 关闭配置式普通工具，但宿主仍可能提供内置工具和已授权 MCP；两个专业子级通过独立白名单收窄。这是名称级选择策略，服务端认证和用户权限仍由宿主执行。

## 自主实现

[collaboration/contracts.py](../../researchflow/collaboration/contracts.py) 新增：

- `LiteratureTask`、`FullTextTask`：独立任务输入。question 上限 1500 字符；题录最多 5 篇；全文必须指定库，文档/版本必须为 64 位十六进制哈希，物理页从 1 开始。禁止额外字段。
- `DelegationPlan`：恰好两个不同职责任务，request_id 一致、subtask_id 不重复。这些是应用关联 ID，不是原生运行标识。
- `LiteratureReport`：completed / partial / insufficient_evidence。部分完成与证据不足必须解释缺失；题录逐字段匹配工具快照。`evidence_records()` 在程序中生成稳定 `meta_` ID，兼容既有元数据引用契约，不要求模型计算哈希。
- `FullTextReport`：复用 `AnswerDraft`，回传本轮正文证据 ID 与引用答案；引用必须属于回传 ID。保留既有 `ev_` 身份，不用题录 ID 冒充全文依据。完整 chunk、来源、版本与页码仍从实际工具收据取得，避免让模型重新抄写整个 chunk。
- `validate_report`：限制紧凑 JSON 至 128000 字节，校验角色、任务关联、元数据快照、全文库与过滤范围、证据存在于快照、页码及连续引句/候选索引。没有提供观测证据时不能接受有依据答案。始终 `claim_support_verified=false`。

这里的“观测证据”由宿主传入。函数只检查 supplied snapshots 一致性，不证明数据真实来自 API，也不重新读取当前数据库。6.10 接实际工具收据后，全文仍须复用 6.8 的 `verify_draft` 做当前版本核验；语义支持另作人工评阅。模型输出不能自报 run_id 或把 claim_support_verified 改为 true。

[collaboration/native.py](../../researchflow/collaboration/native.py) 的 `build_profiles()` 构造原生 `AgentConfig` / `CustomSubagentConfig` / `SubagentsAppConfig`，返回全新对象；仅做数据配置，不注册全局角色、不启动图、不新增调度器。

| 配置项 | 文献角色 | 全文角色 |
|---|---|---|
| tools 白名单 | academic_search_papers / academic_get_paper_details | pdf_library_search_library / pdf_library_get_evidence |
| 模型 | deepseek-flash，thinking=false | 相同 |
| 原生 max_turns | 4 | 4 |
| timeout_seconds | 120 | 300 |
| Skill | [] | [] |
| 显式禁止 | task、batch_task、bash、ask_clarification、present_files | 相同 |

两类角色都没有另一类检索、Shell、普通文件或 Agent 管理工具。配置片段的 max_total_per_run=2 限制 Lead 的委派次数；只有交给真实运行配置后才生效。本轮不宣称已验证运行中的共享预算；max_turns 也不能当作 SDK 内部重试次数或精确 Token 上限。全文提示中的两轮检索约束还须在 6.10 接上程序限制。

Academic 的两个完整工具名来自阶段 1.5 实际发现记录。`pdf_library` 是本轮提出的 MCP server key；根据本地 [mcp/tools.py](../../backend/packages/harness/deerflow/mcp/tools.py) 的 server_name + `_` + raw_name 规则生成候选名，尚未注册。`validate_catalog` 会在装配前拒绝缺失或重复的绑定，6.10 必须用实际工具发现结果核对后执行。

## 本轮验证

测试使用合成题录/片段与工具占位符；原生 registry、Executor 初始工具筛选和中间件策略函数实际执行。没有创建或运行子 Agent 图，没有执行占位工具。

- 47 项定向测试通过（13.06 秒）：任务/角色关联，输入边界，题录改写，库/文档/版本/页过滤，未知证据/错页/伪造引句，状态一致性，禁止自报原生 ID，工具目录缺失/重名。
- 原生工具隔离：混合目录中同时包含两类检索及 task/bash/web_search/read_file/update_agent；每类子级仅留下自己两项。中间件视图不修改共享对象；故意向最终集合塞入 bash 或跨角色工具会被原生审计拒绝。
- 隔离进程预览通过，保护配置/凭证文件与网络访问；protected_file_attempts=0、network_attempts=0，LLM/MCP 调用和委派均为 0。预览属于合成目录上的配置验证，不是实际 MCP 可用性验收。
- 全量 ResearchFlow：844 passed（55.84 秒），比 6.8 新增 47 例；5 个新增 Python 文件 Ruff lint / format 检查通过。
- 中途新增测试的引用断言插入位置有误，出现 1 failed / 46 passed；已修正、保留失败日志并完成上述重跑。上游既有测试失败、依赖冲突和人工评阅缺口保持记账。

## 复现与预览

从 `<REPOSITORY_ROOT>` 根目录运行，继续复用现有环境：

```powershell
$env:UV_CACHE_DIR='<LOCAL_CACHE_ROOT>/uv'
$env:TEMP='<LOCAL_TEMP_ROOT>'
$env:TMP='<LOCAL_TEMP_ROOT>'
uv run --no-sync --project backend -m pytest researchflow/tests/test_collaboration.py -q -p no:cacheprovider
uv run --no-sync --project backend python -B -m researchflow.tests.collaboration_preview_probe --output <LOCAL_DATA_ROOT>/6.9-validation/native-preview.json
```

预览 JSON 包含候选 Lead 配置、角色提示词/白名单、输入输出 schema、原生策略函数的筛选结果及源码哈希；它不会安装这些配置。归档见 [native-preview.json](../researchflow/evidence/stage-6.9-contracts-2026-11-27/native-preview.json)、[验收记录](../researchflow/evidence/stage-6.9-contracts-2026-11-27/validation.json)。

下一步仅 6.10：接入原生真实委派与故障处理，记录工具发现、并行重叠、回传/汇总、真实标识及用量；本轮停止。理解检查：为什么提示词写“只查元数据”后，还要在显式工具和中间件工具两个位置检查白名单？
