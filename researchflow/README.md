# ResearchFlow：Academic MCP、科研 Skill 与任务级评测（至4.4首批执行）

当前实现论文数据模型、arXiv 异步客户端及两个 FastMCP 工具，提供 stdio 启动入口。已完成离线回归、真实 arXiv MCP 调用，以及 DeerFlow UI → Agent → 两个学术工具 → ToolMessage → 最终回复的单样本端到端验证。离线 pytest 中的论文为合成 fixture；stage-1.6 的两份 live 证据包含实际 API 元数据，二者不能混用。

阶段1最小真实工具链、阶段2.1–2.5注明范围及阶段3最小真实报告/Skill/引用核验已完成；OpenAlex继续后置。4.1已新增保守快照契约，4.2已实现持久最终消息去重和离线用量对账；正式评测仍待后续。源码与边界见 [任务级观察指南](../docs/researchflow/OBSERVABILITY.md)、[阶段3真实结果](../docs/researchflow/STAGE_3_4_R2.md)。

## MCP Server、Client、Tool 的关系

- Server 公布工具 schema 并执行操作；Academic MCP Server 通过 provider 读取学术数据。
- Client 负责连接、initialize、tools/list、tools/call；DeerFlow 已有这层能力，入口见 `backend/packages/harness/deerflow/mcp/`。
- Tool 是一个具体操作。适配器 `langchain_mcp_adapters/tools.py::convert_mcp_tool_to_langchain_tool()` 把服务端 inputSchema 转成 LangChain StructuredTool 的 args_schema；模型产生调用意图后，后端才真正执行。

1.1 定义数据契约，1.2 实现 HTTP 数据源客户端，1.3 将它适配成 MCP 工具。HTTP 客户端读取 arXiv；MCP Client 与我们的 MCP Server 通信，这两种 Client 的协议和职责不同。

## 文件与契约

| 文件 | 职责 |
|---|---|
| `schemas.py` | Paper、PaperSearchRequest、PaperDetailsRequest、PaperSearchResult、PaperDetailsResult |
| `providers/base.py` | AcademicProvider Protocol：source、两个异步读取方法及 aclose |
| `providers/arxiv.py` | ArxivProvider：异步 HTTP、Atom 解析、年份过滤、有限分页和连接释放 |
| `providers/cached.py` | CachedAcademicProvider：完整结果的读取缓存、重验、故障回退与生命周期包装 |
| `providers/deduplicated.py` | DeduplicatingAcademicProvider：缓存外的单源检索去重，详情与生命周期委托原实现 |
| `research/identifiers.py` | DOI/arXiv 比较键、显式版本与标题候选键；不改原始字段 |
| `research/dedup.py` | 保留原始成员/来源的 DedupReport、标识连通分量及冲突/版本隔离 |
| `research/citations.py` | 独立引用核验 API/CLI：编号映射、证据一致性、URL/字段检查；不验证科学结论 |
| `server.py` | AcademicMCP、create_server、stdio main、共享 provider 生命周期与工具错误边界 |
| `reliability/errors.py` | ErrorCode、AcademicError、固定公开文案和 HTTP 状态分类 |
| `reliability/retry.py` | Retry-After 解析、读取重试白名单、有限退避与随机抖动 |
| `reliability/concurrency.py` | RequestGate：并发上限 1、请求起点间隔、共享冷却及关闭时的 drain |
| `reliability/cache.py` | ResultCache Protocol、参数摘要键、MemoryTTLCache 的 TTL/LRU/容量控制 |
| `tests/test_schemas.py` | 请求边界、来源一致性、缺失元数据和 JSON 往返的离线测试 |
| `tests/test_arxiv.py` | MockTransport 合成 Atom、分页、HTTP/解析错误、超时、取消和生命周期测试 |
| `tests/test_server.py` | 注册、SDK 直接分发、严格参数、结果转换、错误脱敏、生命周期及 stdio 启动测试 |
| `tests/test_cache.py` | 合成元数据下的 TTL、淘汰、键隔离、损坏/不可用回退、取消和关闭测试 |
| `tests/test_dedup.py` | 合成标识格式、跨来源/版本/冲突链、标题候选及缓存外去重测试 |
| `tests/skill_discovery_probe.py` | 真实 DeerFlow 解析/存储/目录/元数据工具的受保护独立进程预览 |
| `tests/test_skill_discovery.py` | 将隔离发现验证纳入回归，不读取真实配置或发模型/论文请求 |
| `tests/stdio_fixture_server.py` | 仅用于测试的 stdio 子进程，生产 server 与继承生产 provider 的计数/屏障包装，注入 MockTransport |
| `tests/mcp_stdio_probe.py` | 真实 MCP Client 验证、结果断言与可选 JSON 证据导出 |
| `tests/test_mcp_stdio.py` | 将协议验证纳入 pytest；不自动写仓库证据文件 |
| `config/academic.windows.example.json` | 针对当前 Windows 路径的最小 MCP 配置片段，默认禁用 |
| `tests/deerflow_config_probe.py` | 用 DeerFlow 配置模型和适配器隔离验证该片段；不访问真实配置或执行检索 |
| `tests/live_mcp_probe.py` | 必须显式传 --live 的在线 MCP 冒烟；保存真实成功或失败结果，不被 pytest 默认收集 |

Paper 的 paper_id、source、title 必填且不能空白；其他元数据允许缺失。缺失日期/摘要/DOI/URL 为 None，JSON 中为 null；空 authors 表示未提供作者信息，不能据此推断没有作者。只验证 URL 是 HTTP(S)，不发请求验证链接可达性。客户端会从 arXiv 提供的摘要 URL 提取 ID 并保留版本号；2.5 在独立模块生成 DOI/arXiv 比较键并保留原字段，跨来源能力目前仅有合成记录测试，未接入第二个真实数据源。

检索默认 limit=10，本轮应用契约上限为 50；这是项目边界，不是 arXiv 官方限额，也尚无运行时配置开关。年份端点包含在范围内，必须为 1–9999 的整数且不倒置。bool/float/数字字符串不能充当 limit/年份。每个请求拒绝未知字段，避免拼错参数却静默查询。

结果 envelope 含 source、data、warnings，单源 envelope 内的每篇 Paper.source 必须一致。成功无匹配可返回 data=[]；详情不存在或网络失败必须明确报错。2.1 将预期数据源失败统一为 AcademicError，再由 MCP 边界转换为带安全 JSON 文本的 ToolError，详见末节。

## 为什么用 Protocol 和 async

AcademicProvider 描述调用者依赖的行为，不要求所有实现继承同一个基类。arXiv 客户端实现相同接口，就能作为 provider 使用。这是类型检查器使用的结构约束；Protocol 不会自动运行方法、检查实际返回值或证明 HTTP 实现正确，本轮没有宣称静态类型检查已通过。

search_papers 接收 PaperSearchRequest，get_paper_details 接收 PaperDetailsRequest，分别返回对应结果。只是把函数声明成 async 并不会自动让内部阻塞 I/O 变成异步；1.2 实际使用 httpx.AsyncClient。由持有 provider 的调用方 await aclose，或使用 async with，释放共享连接池。

## 目录、依赖与扩展边界

遵循上游 extension-first 要求，已查阅 Python 扩展契约及示例。当前纯模型/接口不需要 Gateway hook，也不导入 app/deerflow 或加载 plugins；按任务书既定 Academic MCP 方向隔离在 researchflow/。它暂时是普通 Python 包，不是独立 uv 子项目、已安装 distribution 或可部署扩展。

复用现有锁定后端环境中的 Pydantic/httpx/MCP SDK/pytest/Ruff，不新增 pyproject、依赖或锁文件；封装、独立依赖管理与部署方式留到实际需要时再确认。已核实安装的 httpx 为 0.28.1、mcp 为 1.30.0；XML 使用 Python 标准库。现有 Gateway 不导入本包，不需要重启服务。

从仓库根目录执行：

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
uv run --no-sync --project backend python -m pytest researchflow/tests -q -p no:cacheprovider
uv run --no-sync --project backend ruff check --config backend/ruff.toml researchflow
uv run --no-sync --project backend ruff format --check --config backend/ruff.toml researchflow
```

以上 pytest 默认不消耗模型额度、不访问外部网络、不初始化 Gateway/数据库，包含 stdio 启动/EOF、离线协议与 Skill 发现验证。在线 MCP 冒烟必须显式运行 live_mcp_probe --live；UI 验证是另一次受控模型任务，见 1.6。当前 303 个离线测试通过；测试及真实执行结果记录于 `docs/researchflow/PROGRESS.md`。

## 1.2 源码阅读路线

先读 `providers/base.py::AcademicProvider`，再读 `providers/arxiv.py`，最后对照 `tests/test_arxiv.py` 的合成输入和预期结果。数据源层只处理查询与元数据，所以测试不需要启动 MCP；同一实现也能由其他 Python 调用方复用。

当前检索调用顺序：`ArxivProvider.search_papers()` → `_operation_budget()` → `_search_pages()` / `_search_query()` → `_fetch_feed()` → `retry_read()` → `_fetch_once()` → `_parse_feed()` → `_parse_paper()` → `PaperSearchResult`。其中预算和重试是 2.2 新增。

当前默认 MCP 工厂为 DeduplicatingAcademicProvider → CachedAcademicProvider → ArxivProvider；缓存命中不进入 HTTP，冷/热读取都会经过外侧去重。直接使用 ArxivProvider 的调用方仍沿用原路径。去重不改变查询或详情 ID 参数，不会为了补满 limit 而追加 HTTP。

1. `_search_query()` 保留调用方的 arXiv 查询表达式，例如 `all:synthetic`、`ti:"synthetic phrase"`，不调用模型改写关键词。年份过滤给原表达式加括号，再追加 submittedDate 范围；上下界为对应年份首日 00:00 与末日 23:59 GMT。单侧缺省分别使用契约允许的 0001/9999，尚未进行真实 API 兼容性验证。
2. `_fetch_feed()` 经 retry_read 调用 `_fetch_once()`，后者使用固定 HTTPS 地址与 httpx 的 params 编码，避免把查询中的 `&` 解释成另一个 HTTP 参数。一个 provider 复用一个连接池；RequestGate 的锁覆盖间隔/共享冷却等待、请求及响应读取，并发调用会排队。失败响应与锁在退避之前释放；2.2、2.3 的策略详见对应章节。
3. Atom 是带命名空间的 XML。`_parse_feed()` 先确认 feed，再读取论文及 OpenSearch 的 totalResults/startIndex。HTTP 成功仍可能含错误 entry，必须额外识别；缺失分页信息、错误根节点、畸形 XML、DOCTYPE 或无效论文会报错。
4. `_parse_paper()` 提取标题、按顺序排列的作者、摘要、DOI 和实际提供的链接。只折叠文本布局空白；缺失可选字段保留 None/空列表，不生成 DOI 或 PDF URL。published 是首次提交日期，按 UTC 转为 date，不以 updated 替代；存在但无效的日期会报错。
5. `_search_pages()` 每页最多 10 条，总数不超过请求 limit（最多 50）。按实际收到条数推进 start，短页仍会继续，直到达到总数/limit。空中间页、错误起点、超量页面会报错；最多 limit 页，每页最多 3 次 HTTP 尝试，上限为 3×limit 次尝试，并受整个操作 45 秒预算约束。只重试失败的页；后页最终失败时整次检索失败，不返回部分成功。

详情入口 `get_paper_details()` 使用 id_list，不混入 search_query。当前只接收单个裸 arXiv ID（现代/旧式格式，可带 vN），不接受网页 URL 或逗号列表；只做语法与响应一致性检查，不能证明 ID 存在。不带版本号时允许 API 返回最新版本；带版本号时必须完全匹配。成功空 feed 抛 PaperNotFoundError，错误论文/版本抛 ArxivParseError。

## 请求边界与失败语义

| 边界 | 当前行为 |
|---|---|
| HTTP | connect 超时 5 秒，read/write/pool 超时各 20 秒；一次 HTTP 请求的总时限 30 秒，不含排队/节流等待 |
| 操作预算 | 一次 search_papers/get_paper_details 共 45 秒，覆盖所有页、排队、节流、退避与 HTTP；耗尽明确失败，不返回部分结果 |
| 重试 | 仅白名单中的幂等读取故障，每页最多 3 次尝试（包含首次）；Retry-After 超出剩余预算时停止 |
| 缓存 | 新建默认 MCP 服务内，完整无警告的成功元数据缓存 300 秒；每项最多 256 KiB、最多 128 项/4 MiB 结果字节，先达到的限制生效 |
| 去重 | 默认检索在缓存外按标识去重，保留首次出现记录；不同/未指定 arXiv 版本、冲突证据不静默合并；可能返回少于 limit 条 |
| 响应 | 每页解码后最多 2 MiB，分块读取；不跟随重定向，不下载 PDF |
| 节流 | 共享同一 RequestGate 的调用串行，请求准入起点至少间隔 3 秒；失败请求也计入间隔，合法 Retry-After 延长共享冷却 |
| 生命周期 | provider 拥有客户端及注入的测试 transport；同一事件循环内复用；关闭先拒绝新/排队请求，再等待槽位退出后关闭客户端，不能关闭后复用 |
| 成功无匹配 | PaperSearchResult.data=[]，表示检索确实成功且没有匹配 |
| 失败 | 预期 HTTP/网络/解析/API/未找到失败统一为 AcademicError；程序缺陷向上传播，由 MCP 边界转换为 internal_error |
| 取消 | CancelledError 保持取消语义，锁与响应上下文负责清理；不转换成成功结果 |

“无结果”和“请求失败”若都变成空列表，Agent 就无法区分“没有论文”与“没有取得可靠结果”。当前不打印上游错误摘要，避免其中的查询输入进入普通错误消息；工具边界抛 ToolError，1.4 已通过客户端观察到 isError=true。

已查阅 [arXiv API 手册](https://info.arxiv.org/help/api/user-manual.html)、[API 使用条款](https://info.arxiv.org/help/api/tou.html)（2026-11-25）。使用条款的请求间隔/单连接限制适用于受控机器整体；MCP 生命周期复用一个 provider，但多实例/多进程部署仍需协调全局额度。分页、日期语法、元数据及错误 entry 依据官方手册；1.2 只测离线，1.6 才进行了真实检索与详情调用。

统一异常在 2.1 完成，有限重试/退避在 2.2 完成，同一 gate 内控制在 2.3 完成，内存缓存在 2.4 完成，去重在 2.5 的已注明范围内完成。真实多源仍未接入，用户已确认 P1 OpenAlex 后置；1.6 的一次真实链路通过不证明完整可靠性已经实现。

## 1.3 FastMCP 原理与源码阅读路线

本地安装的是 MCP Python SDK 的 `mcp.server.fastmcp.FastMCP`，版本 1.30.0；不是另行安装的同名 fastmcp 包。已对照 [该版本官方服务端说明](https://github.com/modelcontextprotocol/python-sdk/blob/v1.30.0/docs/server.md)。本轮使用现有版本，不采用最新版本的示例来假定本地 API，也未升级依赖。

SDK 源码位于 `backend/.venv/Lib/site-packages/mcp/`。这是当前安装证据，不是我们修改或提交的代码：

| SDK 符号 | 作用 |
|---|---|
| `server/fastmcp/server.py::FastMCP.tool` | 注册工具；函数签名与注解成为输入/输出 schema |
| `server/fastmcp/tools/base.py::Tool.from_function`、`Tool.run` | 识别 Context、生成函数元数据、校验并执行函数 |
| `server/fastmcp/utilities/func_metadata.py::FuncMetadata` | 参数预解析、Pydantic 校验、结果转换；返回模型时生成结构化 JSON 及文本内容 |
| `server/fastmcp/server.py::lifespan_wrapper`、`FastMCP.run_stdio_async` | 将应用 lifespan 接到低层服务器，使用 stdin/stdout 传输 |
| `server/lowlevel/server.py::Server.call_tool` | 包装 CallToolResult；异常结果设置 isError=True |

本项目 `server.py` 的阅读顺序：

1. `AcademicContext` 保存共享 provider；`create_server()` 注册工具时不创建 HTTP 资源。服务器进入 lifespan 才调用 provider_factory，一次创建，退出时在 finally 中 await aclose。
2. 两个工具通过 `@server.tool(structured_output=True)` 注册，复用现有结果模型。Context 是 SDK 注入的请求上下文，不会成为模型需要填写的参数。
3. `AcademicMCP.call_tool()` 先用 PaperSearchRequest/PaperDetailsRequest 校验原始参数，再调用父类分发。SDK 1.30.0 的 ArgModelBase 默认忽略多余字段，而且有预解析；仅在工具函数内校验，会来不及发现已被丢弃的 `limti`。这里覆盖公开分发方法，保留 SDK 的注册、执行和转换机制，不修改 SDK/DeerFlow。
4. 工具函数从 `ctx.request_context.lifespan_context.provider` 取得同一个 provider，创建请求模型并 await 数据源。`_provider_result()` 将预期失败转换为不含原查询/URL的 ToolError，程序缺陷返回明确失败并只记录异常类型；CancelledError 不会被 Exception 捕获。
5. 工具结果返回 PaperSearchResult/PaperDetailsResult。1.3 先用 SDK 直接分发测试验证 JSON 文本与结构化数据；1.4 再通过真实 Client/stdio 验证 CallToolResult/isError，见下节。两类测试覆盖的边界不同。

为区分非法 ID 与程序缺陷，1.3 给客户端新增 ArxivIdentifierError（ValueError 子类），不改变原有格式判断。普通 ValueError 不再一律解释成 ID 错误。2.1 保留该区别，将预期异常纳入 AcademicError；错误码与文案在 reliability/errors.py 统一定义。

已注册工具参数：

| 名称 | 输入 | 输出 |
|---|---|---|
| `search_papers` | query；limit 默认 10、范围 1–50；year_from/year_to 可选 | source、论文列表 data、warnings |
| `get_paper_details` | paper_id：单个裸 arXiv ID，可带 vN | source、单篇 data、warnings；不存在明确报错 |

参数是平铺对象，例如 `{"query":"all:synthetic","limit":2}`；这是说明格式的示例，不是真实检索记录。工具声明只读、非破坏性，并提示依赖外部数据；这些 annotation 是提示信息，不是权限隔离措施。

从仓库根目录启动 stdio 的命令：

```powershell
uv run --no-sync --project backend python -m researchflow.server
```

该命令等待 MCP JSON-RPC 输入，不提供普通聊天交互，也不监听 HTTP 端口。后续由 MCP Client 启动并连接它；当前不修改 DeerFlow 配置。`main()` 将日志固定写到 stderr、级别 WARNING；stdout 专供协议，不打印启动横幅/调试信息。不要使用 `2>&1` 将日志合并回协议输出。测试已验证合成诊断仅在 stderr，以及真实子进程收到 EOF 后正常退出、stdout 为空。

1.2 自测题答案：HTTP 200 只证明 HTTP 层成功响应，仍须检查 Atom 错误 entry；后页失败意味着没有取得完整结果，不能把前页伪装成整次检索成功。1.3 的工具层继续保留这一区分。

## 1.4 MCP Client 独立验证

1.3 的单元测试直接调用 FastMCP 方法，不能证明管道传输、协议握手和低层错误包装正确。1.4 使用已安装的 SDK 1.30.0，以独立 Python 子进程运行服务器，父进程用真正的 ClientSession 发消息；没有替换 get_context 或伪造请求上下文。

已查阅 [该版本客户端示例](https://github.com/modelcontextprotocol/python-sdk/blob/v1.30.0/docs/client.md)，并核对本地源码：`mcp/client/stdio/__init__.py::stdio_client()` 启动进程、逐行编码/解码 JSON-RPC，退出时关闭 stdin 并等待进程；`mcp/client/session.py::ClientSession.initialize()` 协商后发送 InitializedNotification，`list_tools()`/`call_tool()` 发起实际协议请求。成功工具返回还会按 outputSchema 校验，错误结果则需要调用方检查 isError。

```mermaid
sequenceDiagram
    participant C as MCP Client
    participant S as 服务器子进程
    participant H as MockTransport
    C->>S: initialize
    S-->>C: 协议版本与能力
    C->>S: notifications/initialized
    C->>S: tools/list
    S-->>C: 两个工具及 schema
    C->>S: tools/call
    S->>H: arXiv HTTP 请求
    H-->>S: 合成 Atom 或模拟故障
    S-->>C: CallToolResult 与 isError
    C->>S: 关闭 stdin
    S->>H: 关闭共享客户端
```

验证分两层：

- 生产入口 `python -m researchflow.server`：真实初始化与工具发现，不发工具检索请求。
- 测试入口 `python -m researchflow.tests.stdio_fixture_server`：使用同一个 create_server/ArxivProvider，只把 HTTP 换成 MockTransport；通过 MCP 调用工具并验证真实解析/分发/序列化路径。该子进程内将请求间隔置零，因为 HTTP 完全模拟；生产节流不变，3 秒间隔已有 1.2 测试，不能将本轮耗时作为性能数据。

源码阅读顺序：`tests/mcp_stdio_probe.py::_discover()` → `verify_offline_stdio()` → `tests/stdio_fixture_server.py::fixture_provider()`/`FixtureTransport.respond()` → 生产 `server.py`/`providers/arxiv.py`。`collect_evidence()` 汇总已观察结果和生命周期日志，`test_mcp_stdio.py` 将同一验证路径纳入回归。

2026-11-25 保存的证据显示，两入口协商版本均为 `2025-11-25`，发现 `search_papers`、`get_paper_details`。serverInfo.version 的 `1.30.0` 来自 SDK 默认版本，不代表 ResearchFlow 自有发行版本。

| 覆盖项 | MCP 调用数 | 实际预期结果 |
|---|---:|---|
| 检索、详情、空结果、故障后再次成功 | 4 | isError=false；结构化数据与 JSON 文本一致 |
| 缺参、未知参数、bool/string limit、倒置年份、超限 | 6 | isError=true；不进入 HTTP |
| 非法 ID、论文不存在 | 2 | isError=true；非法格式不进入 HTTP |
| HTTP 429、HTTP 超时 | 2 | isError=true；无伪空成功 |
| 畸形 Atom、HTTP 200 内的错误 entry | 2 | isError=true |
| 第二页失败 | 1 | isError=true；不返回第一页的部分成功 |
| 程序异常、未知工具 | 2 | isError=true；会话仍可继续 |

共 19 次工具调用：4 个成功结果、15 个显式错误结果。子进程日志确认 provider 创建 1 次、模拟 HTTP 请求 12 次、transport 关闭完成；这里的 12 次不是外部网络请求。故意注入的 RuntimeError 类型日志及未知工具警告均出现在 stderr，属于预期测试输出；模拟的私有输入标记没有出现在响应或日志中。成功空结果为 data=[]/isError=false，与错误结果不同。

证据文件：[stage-1.4-mcp-stdio-offline-2026-11-25.json](../docs/researchflow/evidence/stage-1.4-mcp-stdio-offline-2026-11-25.json)。保存实际初始化、工具 schema、19 个响应、脱敏诊断、SDK/Python/HEAD 及代码 SHA-256；不保存原始错误输入或真实凭证。它是离线协议记录，不是真实论文或模型调用记录。

重跑协议测试：

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
uv run --no-sync --project backend python -m pytest researchflow/tests/test_mcp_stdio.py -q -p no:cacheprovider
```

如需另存一次新证据，使用一个尚不存在的文件名；probe 会拒绝覆盖已有证据：

```powershell
uv run --no-sync --project backend python -m researchflow.tests.mcp_stdio_probe --output docs/researchflow/evidence/stage-1.4-mcp-stdio-offline-rerun.json
```

默认 pytest 只做临时进程/文件验证，不会改写仓库证据。1.4 当时全部 119 个测试通过，协议部分是 1 个集成测试内的 19 次调用，不能把它写成 19 个新增 pytest 用例。2.1 的 probe 为 25 次调用，2.2 为 29 次，2.3 为 32 次，2.4 为 43 次，2.5 为 47 次；重跑上面的命令会使用当前代码，历史 JSON 保持不变。1.4 本身没有验证真实 arXiv 或 DeerFlow Agent；这些后来由 1.6 的独立记录补齐。

1.3 自测题答案：stdout 承载 JSON-RPC，日志必须写 stderr，防止协议解析受污染；共享 provider 复用连接池和限流状态，由服务器 lifespan 统一创建/关闭。

## 1.5 DeerFlow 配置示例与接入记录

本轮先读本地 `extensions_config.example.json`、`backend/docs/MCP_SERVER.md`，再核对以下实际源码：

| 路径/符号 | 本次确定的行为 |
|---|---|
| `backend/packages/harness/deerflow/config/extensions_config.py::McpServerConfig` | stdio 接收 command/args/cwd/env；tool_name_prefix 默认 true；session_init_timeout 默认 60 秒；tool_call_timeout 默认 None |
| 同文件 `ExtensionsConfig.resolve_config_path()` | 显式路径优先，其次 DEER_FLOW_EXTENSIONS_CONFIG_PATH；不另造一套配置查找规则 |
| `backend/packages/harness/deerflow/mcp/client.py::build_server_params()`、`build_servers_config()` | 只构建已启用服务，stdio 的 cwd 会传入适配器 |
| `backend/packages/harness/deerflow/mcp/tools.py::_prepare_server_client()`、`_discover_server_tools()` | 按服务器配置决定名称前缀；带前缀分支使用 MultiServerMCPClient.get_tools |
| 同文件 `_make_session_pool_tool()` | 工具调用采用配置的 cwd；未配置时可能落到 thread 工作目录 |
| `backend/app/gateway/routers/mcp.py::_stdio_command_name()`、`_validate_mcp_update_request()` | 管理 API 限制启动命令形态/允许名单；普通绝对解释器路径会被拒绝。源码明确区分 API 输入与本地高级配置 |
| `backend/packages/harness/deerflow/config/AGENTS.md` 与 `extensions_config.py` | 运行时修改需同时持有进程锁与文件锁，采用共享原子替换，避免覆盖并发更新 |

已存在的本地启动器 `.tools/deerflow.ps1` 为 Gateway 指定根目录的 extensions_config.json，并从 backend/ 启动 Gateway。准备阶段只检查真实配置存在；获授权后以原始 JSON 读改写函数合并配置，没有展开环境变量占位符、查看或打印原有凭证值，也没有查询真实配置 API。

示例位于 [academic.windows.example.json](config/academic.windows.example.json)。这是供合并的片段，不能拿它覆盖整个真实配置文件：

- 服务器键为 academic，默认 enabled=false；DeerFlow 不会自动读取这个示例文件。
- command 为已确认存在的 `<REPOSITORY_ROOT>/backend/.venv/Scripts/python.exe`，args 为 `[-m, researchflow.server]`；复用现有环境，不安装 distribution、不修改依赖。
- cwd 为 `<REPOSITORY_ROOT>`。研究包暂未安装，必须从仓库根目录导入；这个路径同时覆盖发现和后续 stdio 调用，不依赖 Gateway/thread 的工作目录。
- 显式 tool_call_timeout=60，为整个 MCP 工具调用设置上限；初始化沿用模型默认 60 秒。较大 limit 或慢分页可能触发调用超时，不能承诺所有 50 条查询均在此预算内完成。provider 单次 HTTP 的超时、节流仍独立生效。
- 沿用前缀默认值 true，不添加不需要的 env、headers、OAuth、routing、插件或任务工具配置。该 Windows 路径不适用于 Docker/远程主机，迁移时需重新核实。

当前示例使用本地配置文件管理方式：API/UI 配置写入路径只接受单个可执行命令名，且默认只允许 npx/uvx；不能把这个绝对 Python 路径直接提交给它。这里没有修改安全策略、扩展允许名单或重新打包安装。若以后要求通过 UI 管理这项配置，需要单独讨论启动/封装方案，不在本轮更改架构。

隔离检查命令（从仓库根目录执行）：

```powershell
uv run --no-sync --project backend python -m researchflow.tests.deerflow_config_probe
```

该工具先禁用本进程的 dotenv 自动加载，再用 audit hook 阻止访问 .env/config.yaml/extensions_config.json；仅解析我们自己的示例。首次检查曾拦截到 deerflow.config 导入时的 dotenv 自动加载，文件打开前已阻止；补充禁用开关后检查通过。未修改上游代码、Gateway 环境或真实文件。

检查使用真实 ExtensionsConfig/McpServerConfig 校验示例，确认禁用时 build_servers_config 返回空；随后只在内存中启用副本，模拟 Gateway 的 backend/ 工作目录，通过同一 langchain-mcp-adapters 0.2.2 发现生产 MCP 入口，实际得到：

| MCP Server 原始名称 | DeerFlow 默认前缀后的已观察名称 |
|---|---|
| search_papers | academic_search_papers |
| get_paper_details | academic_get_paper_details |

这是配置模型与适配器的发现验证，不是运行中 Gateway 缓存/授权/Agent 工具装配验证；没有调用论文工具。证据：[stage-1.5-config-preview-2026-11-25.json](../docs/researchflow/evidence/stage-1.5-config-preview-2026-11-25.json)。可用 `--output <新文件名>` 保存重跑记录，已存在文件不会被覆盖。

用户对上述具体操作回复“回答问题，并且继续执行”后，1.5 实际执行如下：

1. 在 `<REPOSITORY_ROOT>/extensions_config.json` 的 mcpServers 下新增 academic，使用示例参数并将 enabled 改为 true。持有 extensions_config_write_lock 和 extensions_config_file_lock，用 read_raw_extensions_config 保留占位符，再用 atomic_write_extensions_config 提交。仅新增本服务对应的 mcpLifecycle 令牌；前后断言确认其他服务器、顶层数据及其他生命周期记录保持一致。没有将解析后的密钥写回文件。
2. 本轮开始时三端口均未监听。执行既有 `.tools/deerflow.ps1 start`，Gateway/前端/Nginx 仅绑定 loopback。前端首次因 Next.js 升级提示退出，原命令重试后恢复；没有执行日志中的升级指令或改变依赖。重试只替换既有进程记录中的 frontend 项，保留 Gateway 记录。
3. Gateway health/readiness、经 Nginx 的 health、前端 3002、入口 2026 共五个 HTTP GET 均为 200；ready 中 database/checkpointer=ok。浏览器入口实际显示 DeerFlow 标题与主标题。端口归属通过监听 PID 的父进程链/启动器记录和 Nginx 确切路径核实，三个监听地址均为 loopback，未占用 3000。
4. 从已提交的真实 academic 项构造只含该服务的配置视图，通过 `deerflow.mcp.tools.get_mcp_tools()` 和独立 MCPSessionPool 发现两个带前缀工具，finally await close_all。使用真实 Harness 包装路径，未只停留在适配器；没有执行其他服务、访问 .env/config.yaml 或调用论文工具。
5. 1.5 当时只完成配置/启动/发现，没有发模型或论文请求；运行中的 Agent 工具选择、ToolMessage 与真实结果后来在 1.6 验证，不能倒写成 1.5 已验证。

对应证据分别为 [配置提交回执](../docs/researchflow/evidence/stage-1.5-config-commit-2026-11-25.json)、[真实 Harness 发现](../docs/researchflow/evidence/stage-1.5-harness-discovery-2026-11-25.json)、[服务健康与归属](../docs/researchflow/evidence/stage-1.5-services-2026-11-25.json)。没有保存完整真实配置或任何凭证；保留原始禁用示例，后续复用时仍需针对目标机器核实路径。

任务书 1.5 的“经许可写入本地配置并启动”已由具体确认满足，1.5 在配置启用/启动/发现范围内完成。119 个回归测试与 Ruff 检查通过；1.6 的成功另有对应真实证据。

## 1.6 真实数据与 UI 端到端验收（2026-11-25）

先验证数据源/协议，再验证模型调度：`tests/live_mcp_probe.py::verify_live_mcp()` 通过生产 stdio 入口执行 search_papers，然后用首条结果的实际 ID 执行 get_paper_details；不注入 MockTransport，也不调用模型。查询为 `ti:"Attention Is All You Need"`，limit=3。

独立 MCP 返回成功，三个检索结果的实际 ID 为 1706.03762v7、2104.04692v3、2501.06425v7；首条标题为 Attention Is All You Need，首次发布日期 2017-06-12，详情与检索相同。标题短语查询也会命中带其他前后词的相关标题，不能把本次查询说成严格字符串相等匹配或穷尽检索。

独立证据：[stage-1.6-live-mcp-2026-11-25.json](../docs/researchflow/evidence/stage-1.6-live-mcp-2026-11-25.json)。记录实际协议结果、两次 CallToolResult、代码 SHA-256 和成功/失败 outcome。重跑会请求真实 arXiv，请使用一个不存在的新文件名：

```powershell
uv run --no-sync --project backend python -m researchflow.tests.live_mcp_probe --live --output docs/researchflow/evidence/stage-1.6-live-mcp-rerun.json
```

再在已登录的原有新对话页面执行一次 UI 任务，沿用 Pro / DeepSeek Flash，要求只执行同样的两个学术工具、最多 3 篇、不下载 PDF、不委派子 Agent，失败则停止。两次自动化填充尝试未产生运行请求；换用键盘输入后才形成有效提交，Network 中只观察到一次本轮 runs/stream POST。没有修改前端代码，也没有重复提交模型任务。

端到端记录：[stage-1.6-ui-live-2026-11-25.json](../docs/researchflow/evidence/stage-1.6-ui-live-2026-11-25.json)，测试对话位于 [本地验收对话](http://localhost:2026/workspace/chats/e8673153-30ba-43fa-a549-18b7a9ba1a65)。原有 hi/只回复 OK 对话及用户其他标签页保留不动。

| 标识/状态 | 实际值 |
|---|---|
| thread_id | e8673153-30ba-43fa-a549-18b7a9ba1a65 |
| run_id | a80f8773-39d6-4be6-a8eb-f716875fced9 |
| trace_id | 8ce9381479d54341b9c082ed6d233051 |
| 持久运行状态 | success；run/messages/events API 均 200 |
| SSE | HTTP 200，metadata=1、updates=65、messages=204、end=1；流正常完成 |
| 持久消息 | human 1、AI 3、ToolMessage 2，共 6 条，has_more=false |
| 实际工具 | academic_search_papers → academic_get_paper_details，两次 status=success |
| 最终页面 | 标题、1706.03762v7、2017-06-12、https://arxiv.org/abs/1706.03762v7 与 API 一致 |

本轮实际消息顺序能直接解释 Agent 循环：

| seq | 消息 | 行为/证据 |
|---:|---|---|
| 3 | AIMessage | 产生 academic_search_papers 调用，参数 query 与 limit=3 正确 |
| 4 | ToolMessage | 回填同一个 tool_call_id，包含来自 arXiv 的三条结构化元数据 |
| 5 | AIMessage | 根据上一步首条结果产生 academic_get_paper_details，paper_id=1706.03762v7 |
| 6 | ToolMessage | 对应详情调用的 tool_call_id，返回相同论文 |
| 7 | AIMessage | 不再调用工具，输出最终字段与成功说明 |

搜索调用/结果共享 `call_00_I5tsMbfLB6oFXbsTB5wu0888`，详情调用/结果共享 `call_00_ET_dI3Trwz8WwZyRsSFP9M45185`。不能仅靠论文标题或消息顺序猜关联，必须使用 tool_call_id。两个 ToolMessage 的文本 JSON 与 structured_content 一致，也与独立真实 MCP 的检索/详情结果逐字段一致；本次没有 tool_search、其他来源或子 Agent 调用。

证据采集采用同源已登录会话读取当前测试 run 的 `/api/threads/{thread_id}/runs/{run_id}`、`/messages` 和过滤后的 `/events`，只保留明确允许字段；没有读取 Cookie、API Key、完整 kwargs/系统提示词或其他聊天正文。临时 SSE 观察器仅记录状态、标识及事件计数，已恢复原 fetch 并清理临时变量。可从 `backend/app/gateway/routers/thread_runs.py::list_run_messages()`、`backend/packages/harness/deerflow/runtime/events/catalog.py` 和 `backend/packages/harness/deerflow/runtime/journal.py` 对照后端源码。

### 用量与验收边界

本 run 记录模型 deepseek-flash，llm_call_count=3；输入 39018、输出 271、合计 39289。逐条 AIMessage 用量加总与 run 汇总完全一致；缓存读取 20992 属于输入子集，不再额外累加。lead_agent_tokens=39289，subagent_tokens/middleware_tokens 在该 run 记录中为 0。一次 UI 任务并不等于一次模型请求：本次是“决定搜索 → 读取结果后决定详情 → 读取详情后回复”三次。

页面结束后还观察到自动 POST `/api/threads/{thread_id}/suggestions`，HTTP 200。`backend/app/gateway/routers/suggestions.py::generate_suggestions()` 调用 `backend/packages/harness/deerflow/utils/oneshot_llm.py::run_oneshot_llm()`，这是图外的追问建议生成，不能把主 run 的 3 次调用/39289 token 当作全部供应商账单。该附加请求的 token 和实际金额未取得，证据记为 null，不记 0；没有为了计量改动上游或再调用模型。

最终离线回归为 119 passed，Ruff lint/格式通过；新增的是显式在线诊断脚本及两份真实证据，未新增会自动联网的 pytest 用例。单条真实链路通过满足阶段 1 的最小验收，不构成可靠性、检索质量或性能实验；年份过滤、罕见元数据、并发/多实例/网络故障仍只有已注明范围的离线覆盖。

1.5 自测题答案：进程锁只能协调同进程线程，跨 Gateway 进程仍需文件锁；工具发现只验证名称/schema，真实 Agent 调用还需检查 AI tool_calls、ToolMessage、最终结果和运行终态。本轮补齐了后面这条实际链路。

阶段 1 当时完成后停止；随后收到“回答问题，并且继续执行”，进入 2.1。以下记录本次结果，不改写阶段 1 的历史验收。

1.4 自测题答案：ClientSession.call_tool 获得正常 MCP 响应时仍可能包含 isError=true，必须检查该标记；此前 HTTP 完全模拟，且未通过 DeerFlow Agent 链路，因此尚不能声称检索到真实论文。

## 2.1 统一异常：原理、源码与验证（2026-11-25）

上轮自测题答案：两次工具调用对应三次模型决策，依次为决定检索、读取检索结果后决定详情、读取详情后输出最终回复。tool_call_id 把每次 AI 工具调用与返回的 ToolMessage 对应起来；标题可能重复，不能充当调用关联标识。

HTTPX 的异常描述传输细节，调用方需要的是可稳定判断的业务类别。阅读顺序为 `reliability/errors.py::ErrorCode` / `AcademicError` / `error_for_http_status()` → `providers/arxiv.py::ArxivProvider._fetch_feed()` / `_parse_feed()` → `server.py::_provider_result()` / `_tool_error()` → `tests/test_arxiv.py` / `test_server.py` / `mcp_stdio_probe.py`。

```mermaid
flowchart LR
    H[HTTPX 或 Atom 故障] --> P[provider 分类为 AcademicError]
    P --> M[MCP 转成安全 JSON 文本 ToolError]
    M --> R[CallToolResult isError=true]
    B[程序缺陷或无效输出] --> I[MCP internal_error]
    C[CancelledError] --> U[继续向上传播取消]
```

| 条件 | code |
|---|---|
| 参数非法；HTTP 400/422 | invalid_request |
| 未注册的工具 | unknown_tool |
| 合法详情查询得到成功空 feed | not_found |
| HTTPX 连接/读/写/连接池超时、单请求总时限、HTTP 408/504 | timeout |
| HTTP 429 | rate_limited |
| HTTP 401 / 403 | authentication_error / permission_denied |
| 连接、代理、远端协议等传输故障 | network_error |
| 畸形/不合约元数据、解码失败、响应超过已有容量上限 | parse_error |
| HTTP 200 中的 Atom 错误 entry | api_error |
| HTTP 5xx（504 除外） | server_error |
| 其他失败 HTTP 状态、重定向异常 | http_error |
| provider 程序缺陷或返回无效结果 | internal_error（MCP 边界） |

固定 API 地址返回 HTTP 404 只说明该接口请求失败，不能证明论文不存在。只有成功的详情空 feed 才映射 not_found。HTTP 状态会在适用时保留为 http_status；不保留响应正文、URL、请求头或原始异常文案。

AcademicError 的公开内容只有 code、固定 message、代码指定的 source 和可选 http_status。现有 ArxivParseError、ArxivAPIError、ArxivIdentifierError、PaperNotFoundError 保留类名，并继承统一异常；原有 ValueError/LookupError 关系保留。它们改用无参数构造，不再接收任意上游文本。provider 通过 `raise ... from None` 隐藏预期失败的原始异常链；LocalProtocolError、UnsupportedProtocol 等客户端误用仍向上传播，不能被错误归为可恢复的连接故障。

例如模拟 HTTP 429 时，ToolError 的公开 JSON 为：

```json
{"code":"rate_limited","message":"Academic provider rate limit exceeded","source":"arxiv","http_status":429}
```

FastMCP 可能在文本前加执行错误前缀；实际协议结果是 isError=true，错误没有成功结果的 structuredContent。成功结果仍是原来的 source/data/warnings。这次没有定义新的 MCP 错误扩展字段，也没有改变工具输入或成功输出 schema。

`_provider_result()` 在 SDK 转换前将结果转为普通数据，再按对应结果模型重新验证，防止已被修改的模型实例绕过 Pydantic 字段校验。程序缺陷仅记录异常类型，公开返回 internal_error；CancelledError 不被 Exception 捕获。这符合 [HTTPX 异常层级](https://www.python-httpx.org/exceptions/) 和 [Python 3.12 取消异常语义](https://docs.python.org/3.12/library/asyncio-exceptions.html)。脱敏保证针对本模块的错误响应与默认应用诊断；不宣称任意第三方 DEBUG 日志都会自动脱敏。

本轮 142 个离线 pytest 通过，Ruff lint/格式通过。覆盖状态分类、四类 HTTPX 超时、总时限、网络/解码故障、非法 Atom、API 错误、未知程序错误、错误输出、取消传播及故障后的资源复用。模拟私有标记覆盖查询、响应正文、响应头和异常文本，断言不出现在公开错误及所捕获的诊断中。未新增依赖、未改变原超时/节流参数，未实现重试、Retry-After、缓存或去重。

新的独立记录：[stage-2.1-mcp-errors-2026-11-25.json](../docs/researchflow/evidence/stage-2.1-mcp-errors-2026-11-25.json)。真实 stdio Client/Server 执行 25 次工具调用：4 次成功、21 次预期错误；创建 1 个 provider、18 次 MockTransport 请求并正常关闭。21 次是故障注入的预期结果，不能作为线上错误率。协议矩阵位于一个 pytest 集成用例内，不能把 25 次调用另算成 25 个 pytest 用例。保存新记录的命令为：

```powershell
uv run --no-sync --project backend python -m researchflow.tests.mcp_stdio_probe --output docs/researchflow/evidence/stage-2.1-mcp-errors-2026-11-25.json
```

该文件已存在，再跑需换新文件名。旧 stage-1.* 证据和代码 SHA-256 对应当时版本；2.1 修改了 provider/server/probe 后，应使用新的记录绑定当前代码，不要求旧快照哈希与当前相同。

2.1 当时外部论文/模型请求均为 0，没有重启服务或改真实配置。原有长驻 MCP 子进程可能仍加载阶段 1 代码，新行为只通过新建的离线子进程验证，未重新验证运行中 Gateway/UI 的异常路径。2.1 完成后停止；用户随后确认继续，2.2 结果见下节。

理解检查：为什么 401 和 429 应分开分类，不能一律重试？为什么用户取消不能当成 network_error 后继续请求？

## 2.2 有限重试、退避与 Retry-After（2026-11-25）

上轮答案：401 通常需要修正凭证，重复同样请求无助于恢复；429 表示受到限流，适合等待后有限重试。取消表示调用方要求终止，应传播 CancelledError 并清理资源，否则会继续产生用户不希望的请求。

### 原理与源码路线

本轮复用 2.1 的 AcademicError 分类，只对固定 arXiv 地址的 GET 读取重试。没有给 Agent、整次检索或 MCP 调用套重试，避免重新执行已成功的页面，也没有引入新依赖。HTTPX 内建 transport 重试主要处理 ConnectError/ConnectTimeout，不能直接覆盖本轮的状态码与等待策略，见 [官方说明](https://www.python-httpx.org/advanced/transports/)。

先读 `reliability/retry.py::parse_retry_after()` / `_retryable()` / `retry_read()`，再读 `providers/arxiv.py::ArxivProvider._operation_budget()` / `_fetch_once()` / `_fetch_feed()`，最后读 `_search_pages()` 和 `_get_details()`。前者负责策略；数据源负责一次带节流的 HTTP 读取；解析位于重试循环之外。

```mermaid
flowchart TD
    A[开始一次检索或详情：45 秒共享预算] --> B[读取当前页]
    B --> C{HTTP 读取成功?}
    C -->|是| P[解析元数据；按需读取下一页]
    C -->|否| D{属于重试白名单且未到第 3 次?}
    D -->|否| E[返回安全错误]
    D -->|是| W{退避与 Retry-After 能放入剩余预算?}
    W -->|否| E
    W -->|是| S[关闭旧响应后异步等待，再读取同一页]
    S --> B
```

| 策略 | 当前实现 |
|---|---|
| HTTP 白名单 | 429、500、502、503、504 |
| 无状态传输失败 | timeout、network_error；只用于本模块的幂等读取 |
| 不重试 | 401/403/400/404/408/422/501/505 等未列入白名单的状态；解析/API/未找到/参数错误；程序缺陷和取消 |
| 尝试次数 | 每页 MAX_ATTEMPTS=3，即首次 + 最多 2 次重试；预算不足时可能更少 |
| 退避 | 第 k 次失败后 b=min(8, 3×2^(k−1)) 秒，k 从 1 起 |
| 抖动 | j 均匀取自 [0,min(1,8−b)]；无服务端提示时等待 b+j，默认两次等待分别为 3–4 秒、6–7 秒 |
| 服务端提示 | 实际等待 max(b,Retry-After)+j；有效提示可以超过本地 8 秒退避上限，但必须能放入剩余总预算 |
| 预算 | 单次 search_papers/get_paper_details 总计 45 秒，覆盖分页、锁等待、原 3 秒节流、退避及 HTTP；单次 HTTP 原有 30 秒上限保留 |

本地常量是本轮初始参数，不是经过性能调优的结论，也未新增运行时配置。3 秒退避起点使抖动不会被原有最小请求间隔完全抵消。状态白名单优先于大类：例如 HTTP 408 虽被 2.1 分类为 timeout，本轮仍保守地不自动重试；不是所有 timeout/5xx 都一律重试。

根据 [RFC 9110 §10.2.3](https://www.rfc-editor.org/rfc/rfc9110.html#name-retry-after)，Retry-After 支持非负整数秒和 HTTP 日期。秒数直接作为等待下限，日期按当前 UTC 时间换算，已过期日期为 0；无效值退回本地退避。过长的合法提示（包括极大数值）会让本次操作停止，绝不截短后提前请求。日期换算依赖机器时钟；总预算使用单调时钟，避免系统时间调整影响运行计时。

HTTP 错误新增内部数值属性 retry_after_seconds；原始头值不保存到公开错误，to_dict 和 MCP 输入/成功输出/错误 JSON 格式保持不变。重试诊断只写 code、下一尝试序号与等待秒数至 stderr，不写查询、URL、响应内容或凭证。每次失败响应和请求锁在退避前释放，中途读取超时会丢弃本次字节后重新读取；取消不捕获。重试耗尽返回最后的安全错误，总预算取消则返回 timeout。

45 秒预算低于现有 academic MCP 的 tool_call_timeout=60 秒，为 SDK 通信保留余量；这是 provider 操作边界，并非对 MCP 初始化或任意外部 SDK 开销的时间保证。慢速或竞争中的分页也可能因预算失败，不会返回部分成功。2.2 当时仍是单 provider 的锁/节流，未协调所有调用的冷却；2.3 后续补上同一 gate 内的共享控制，跨进程额度协调仍未实现。服务商限制作用于受控机器整体，见 [arXiv 使用条款](https://info.arxiv.org/help/api/tou.html)。

### 离线验证与边界

本轮基线 142 passed in 4.68s，最终 181 passed in 3.92s；Ruff lint 通过，17 个 Python 文件格式检查通过。增加的 39 个用例覆盖恢复/耗尽、非白名单不重试、抖动范围/退避上限、两种 Retry-After、无效/过期/极大提示、分页恢复不重放第一页、共享预算、HTTP 与退避中预算超时、等待中取消、响应关闭与中途读取失败后丢弃字节。测试使用 MockTransport 和虚拟时钟；毫秒级真实计时用例仅验证取消，不测性能。

独立证据：[stage-2.2-mcp-retries-2026-11-25.json](../docs/researchflow/evidence/stage-2.2-mcp-retries-2026-11-25.json)。真实 stdio Client/Server 共 29 次工具调用：7 次成功、22 次预期错误，35 次模拟 HTTP、1 个 provider 并正常关闭。其中 429/503/连接超时三个恢复场景均在第 2 次尝试成功；持续 429/500/读取超时/连接故障最多 3 次，401 和超长 Retry-After 各 1 次。记录包含固定 fixture 标签对应的虚拟请求起点、生命周期、代码 SHA-256 和实际协议结果，不是线上错误率或性能实验。

```powershell
uv run --no-sync --project backend python -m researchflow.tests.mcp_stdio_probe --output docs/researchflow/evidence/stage-2.2-mcp-retries-2026-11-25.json
```

证据已存在，重跑需新文件名。当前 probe 的 fixture 退避使用虚拟时间和确定性抖动；生产请求仍使用真实异步等待与随机抖动。历史阶段证据保持原样，哈希对应各自快照，当前源码由 2.2 新记录绑定。协议矩阵仍为 1 个 pytest 集成用例，包含在 181 中。

2.2 当时没有外部论文/模型请求，没有安装依赖、改上游核心、改真实配置或重启服务。长驻 MCP 子进程可能仍加载旧代码；新行为只在新建的离线子进程验证，未声称运行中 Gateway/UI 的自动恢复已通过。2.2 完成后停止；用户随后确认继续，2.3 见下节。

理解检查：为什么重试应包住单页 HTTP 读取，而不是整个 search_papers？Retry-After=120 秒但只剩 20 秒预算时，为什么应停止而不是等 20 秒后重试？

## 2.3 请求节奏、共享冷却与取消（2026-11-25）

上轮答案：重试单页 HTTP 保留已成功的页，避免重复请求和拼接重复结果；服务端要求等待 120 秒而预算仅剩 20 秒时，应停止，不得把本地预算当成提前请求的许可。

### 原理与源码路线

并发上限限制“同时进行多少次 HTTP 读取”，节流限制“相邻请求何时开始”。HTTPX max_connections=1 只约束池内连接，不能替代请求时间控制。arXiv 仍要求单连接和每三秒最多一个请求，限制覆盖受控机器整体，见 [官方使用条款](https://info.arxiv.org/help/api/tou.html)。本轮保持上限为 1，用 asyncio.Lock 即可表达；不引入允许更大并发的配置。

先读 `reliability/concurrency.py::RequestGate`，再读 `providers/arxiv.py::ArxivProvider._check_open()` / `_fetch_once()` / `aclose()`，最后看 `tests/test_arxiv.py` 的取消/共享控制用例与 `tests/mcp_stdio_probe.py::verify_offline_stdio()`。

`RequestGate.slot()` 的顺序为：检查 provider 开放状态 → 带剩余预算等待锁 → 计算准入时间 → 必要时异步等待并重新检查 → 占用槽位执行 HTTP 与读取响应 → 退出释放锁。准入时间满足：

```text
ready_at = max(上次准入起点 + min_interval, 共享 cooldown_until)
```

锁覆盖完整响应读取，因此慢响应也不能与下一个请求重叠。只在真正准入时推进下一请求起点，取消排队/节流任务不会预占未来时隙。Python 推荐 async with 管理锁释放，取消不会被本模块捕获，见 [Python 3.12 同步原语](https://docs.python.org/3.12/library/asyncio-sync.html#lock)。

HTTP 失败携带有效 Retry-After 时，`_fetch_once()` 在释放 gate 前调用 `defer_for()`，更新所有共享调用的冷却时间。更新只延长、不缩短；等待后重新检查，防止睡眠期间的新提示被忽略。当前重试最终停止后，冷却仍保留，后续新调用也不能绕过。若门控等待无法放入剩余预算，直接在 HTTP 重试循环外转为 timeout，不发请求或额外睡几轮重试。

多个 provider 若要协调同一配额，必须显式传同一个对象；以下只构造对象，不会发网络请求：

```python
gate = RequestGate(min_interval=3.0)
first = ArxivProvider(request_gate=gate)
second = ArxivProvider(request_gate=gate)
# 由持有者在同一事件循环使用，并分别 await first.aclose()/second.aclose()
```

默认每个 provider 创建自己的 gate；当前 MCP lifespan 只有一个 provider，其所有工具调用会共享它。注入的 gate 间隔不能低于 arXiv 的生产下限，避免为提高并发而绕过限制。两个独立 gate 不会自动协商，控制不跨事件循环、线程、进程或机器；部署多个 MCP 子进程时，不能把本实现当成全局额度保证。没有新增 Redis、文件锁或分布式服务。

### 关闭与资源释放

`aclose()` 先标记 closing，让新请求或已排队请求在准入检查处失败，再通过 `RequestGate.drain()` 等待当前槽位退出，最后关闭客户端。drain 使用同一把锁，但不执行请求节流/冷却等待，不会把关闭当成新 HTTP。这样不会在另一个任务读取响应时抢先关闭 transport；关闭一个 provider 也不会关闭共用的 gate 或另一个 provider。

关闭采用排空方式，不主动取消调用方任务。若任务正在槽位内节流/读取，关闭可能等到它退出或原有预算超时；处于重试退避的任务会在下次准入时收到 closed，不能再发 HTTP。调用方仍可主动取消任务，锁和响应上下文负责清理。未新增独立的关闭超时，已有操作 45 秒、单 HTTP 30 秒边界保留。

### 离线验证与边界

基线 181 passed in 4.85s；最终 **195 passed in 4.67s**，Ruff lint/格式通过，18 个 Python 文件已格式化。新增 14 个用例覆盖非法间隔、拒绝低于服务商下限的 gate、两个 provider 共用门控、排队/节流/响应读取中的取消、等待超时不影响在途调用、共享冷却在原调用结束后仍生效、冷却延长重查、关闭时排空/拒绝排队工作、退避中关闭及重复关闭。

独立证据：[stage-2.3-mcp-concurrency-2026-11-25.json](../docs/researchflow/evidence/stage-2.3-mcp-concurrency-2026-11-25.json)。真实 MCP stdio 共 32 次工具调用，9 成功、23 预期错误；37 次模拟 HTTP，1 个 provider 正常关闭。测试 provider 的入口屏障强制两个工具调用重叠，观察到 provider 操作峰值 2、模拟 HTTP handler 峰值 1，关闭时两者均为 0；这验证了“工具可以并发等待，HTTP 仍串行”。长 Retry-After 之后的新调用得到 timeout，未增加 HTTP 请求。

测试入口的 ObservedArxivProvider 仅包裹入口屏障和计数，实际 HTTP、重试、门控、解析及关闭仍调用生产父类。模拟 HTTP 的间隔在该子进程置零，退避/冷却使用虚拟时钟；生产默认 3 秒间隔由单元测试验证，没有用真实 arXiv 压测。协议并发矩阵仍包含在一个 pytest 集成用例内，不能额外加算成 32 个 pytest 用例。

```powershell
uv run --no-sync --project backend python -m researchflow.tests.mcp_stdio_probe --output docs/researchflow/evidence/stage-2.3-mcp-concurrency-2026-11-25.json
```

文件已存在，重跑需新文件名；历史证据不覆盖，哈希对应各自源码快照。2.3 当时外部论文/模型请求为 0，没有改依赖/锁文件、上游核心、真实配置或服务状态，未重新验证运行中 Gateway/UI 的并发行为，不声称线上性能或跨进程限额已通过。2.3 完成后停止；用户随后确认继续 2.4，结果见下节。

理解检查：为什么 max_connections=1 不能替代请求节流？为什么 Retry-After 应保存在共享 gate 中，而不只让当前重试 sleep？

## 2.4 缓存接口与有界内存 TTL 实现（2026-11-25）

上轮答案：max_connections=1 限制池内连接数，连续请求仍可能发得过快，因此需要独立节流；Retry-After 应记录在共享 gate 中，才能同时约束其他排队调用和后续新调用。

### 读取路径与接口

缓存包装完整的 provider 操作，命中时返回已取得的元数据，未命中再进入原 HTTP/分页/重试路径。只有整个读取完成并重新通过结果模型校验后才写入，不会缓存前几页的部分成功。原 ArxivProvider、统一错误、重试和 gate 源码本轮没有改动。

源码阅读顺序：`reliability/cache.py::ResultCache` / `make_cache_key()` / `MemoryTTLCache` → `providers/cached.py::CachedAcademicProvider._read_through()` / `_read_cache()` / `_cache_call()` → `server.py::create_default_provider()` → `tests/test_cache.py` 与 `tests/mcp_stdio_probe.py`。

```mermaid
flowchart TD
    A[校验请求，生成实例隔离的参数摘要键] --> B{存在未过期且校验通过的缓存?}
    B -->|是| C[返回新建的结果模型，无 HTTP]
    B -->|否或缓存故障| D[原 provider：分页、重试、门控]
    D -->|失败| E[原异常继续传播，不写缓存]
    D -->|完整成功| F[重验输出与来源]
    F --> G[无警告且大小允许时写入 TTL 缓存]
    G --> H[返回结果；缓存写失败也可返回有效数据]
```

ResultCache 只约定异步 get/set/delete，键为摘要字符串，值为不可变 bytes；存储不依赖论文模型。CachedAcademicProvider 实现原 AcademicProvider Protocol，负责语义和校验。默认工厂在 lifespan 中延迟创建 `CachedAcademicProvider(ArxivProvider(), cache=MemoryTTLCache())`；注册 schema 时不创建 HTTP 客户端，也不发请求。显式传入其他 provider_factory 的测试/调用方保持原行为。

### TTL、容量与查询键

| 项目 | 当前规则 |
|---|---|
| TTL | 默认 300 秒，从成功写入时起算，到期即 miss；读取只更新 LRU，不延长 TTL |
| 容量 | 最多 128 项、合计 4 MiB 结果字节、单值 256 KiB；超大结果正常返回但不缓存 |
| 淘汰 | 读写时清理已过期项；容量不足淘汰最久未使用项；没有后台任务或持久化 |
| 值 | JSON 包含摘要键及完整结果；每次命中核对键、来源、schema 和警告，再创建新的模型对象 |
| 隔离 | 每个 wrapper 自动生成私有实例命名空间；即使显式共享后端，不同 wrapper 的键也不同 |
| 异常 | 超时、限流、权限、解析、未找到、程序错误均不缓存；成功空检索可缓存；带 warnings 的成功结果跳过缓存 |
| I/O 边界 | 每次缓存 get/set/delete 最多 0.2 秒；失败/超时视为 miss 或忽略写入，用户取消仍传播 |

TTL 使用单调时钟，避免系统日历时间调整影响过期判断；LRU 使用 OrderedDict.move_to_end 维护访问顺序，见 [Python time.monotonic](https://docs.python.org/3.12/library/time.html#time.monotonic) 和 [OrderedDict](https://docs.python.org/3.12/library/collections.html#collections.OrderedDict)。内存实现的方法没有 I/O 或挂起点，适用于单事件循环；不是线程或跨进程共享存储。4 MiB 约束的是已存值字节，不是整个 Python 进程的精确内存上限。

make_cache_key 将版本、实例命名空间、来源、操作和全部已验证参数序列化为按字段名排序的 JSON，再做 SHA-256。请求模型已去除首尾空白并补全默认值，所以省略 limit 与显式默认 limit 可命中同一项。内部空格、引号、大小写、limit、两个年份端点，以及带版本/不带版本的详情 ID 都保持区别；没有把检索表达式当普通自然语言改写，也没有提前做 2.5 的 ID/DOI 去重。

缓存记录不保存原始请求字段，普通诊断不打印键、查询、正文或后端异常文本；摘要并非加密或用户授权机制。当前默认仅缓存公开、无用户个性化的 arXiv 元数据。同一 wrapper 不具备用户身份/权限上下文，不能直接用于未来私有数据源；届时必须从可信上下文隔离用户和权限，不能从模型参数推断身份。本轮没有添加鉴权缓存或修改 Gateway。

### 故障与生命周期

缓存损坏、键错配、来源错配、非法字段或过大载荷会被拒绝并尝试删除，再读取数据源；删除失败同样不阻止读取。缓存不可用时不返回伪造空列表，也不把过期值当作成功结果。缓存错误只记录操作名和异常类型；_cache_call 捕获 Exception，不吞 CancelledError。cache_timeout 限制缓存 I/O，原 provider 的 45 秒预算继续单独约束数据源读取，不把缓存序列化/校验宣称为完整 MCP 时间保证。

wrapper 拥有原 provider 的生命周期，aclose 会标记关闭并委托原关闭逻辑，关闭后不能凭热缓存继续服务。后端由注入它的调用方管理；内存后端没有连接或清理任务，不新增后台资源。当前没有 Redis、磁盘缓存、跨进程复用、运行时缓存配置开关或相同键的并发请求合并；并发 miss 仍可能重复查询，原 gate 继续控制请求额度。程序调用方可直接使用 ArxivProvider 或为 create_server 注入 factory 来绕过缓存。

已验证的热缓存可以在服务端冷却期间返回，因为它不发 HTTP；冷却期间的新查询仍必须通过 gate。这不会改变工具输入、成功 envelope 或公开错误 JSON，也不添加缓存命中 warnings。

### 验证与范围

基线 **195 passed in 5.14s**；最终 **237 passed in 7.14s**，Ruff lint/格式通过，21 个 Python 文件已格式化。新增 41 个缓存用例及 1 个默认 MCP lifespan 工厂用例：TTL 精确到期、LRU/字节容量、键语义和隔离、返回值修改不污染缓存、异常/警告/过大数据不缓存、损坏删除、读写/删除故障、缓存 I/O 超时与取消、关闭竞态，以及过期后数据源失败不返回陈旧结果。

独立记录：[stage-2.4-mcp-cache-2026-11-25.json](../docs/researchflow/evidence/stage-2.4-mcp-cache-2026-11-25.json)。真实 stdio 协议共 **43 次调用，19 成功、24 预期错误，43 次模拟 HTTP**；缓存计数为命中 5、未命中 29、读取故障 2、成功写入 12、写入故障 2。写入数包含同一键到期后的再次写入，不等于当前条目数；工具调用数和 HTTP 次数是不同层次的指标。

协议场景验证了检索/详情/成功空结果命中、300 秒虚拟时间后的重查、两次未找到仍访问数据源、缓存读写同时故障仍返回元数据，以及冷却期间热缓存成功而新查询 timeout。两个工具并发入口峰值仍为 2、模拟 HTTP handler 峰值为 1，关闭时均归零。fixture 的时钟推进和后端故障开关仅用于离线注入，HTTP/解析/重试/门控及缓存包装调用生产实现。

```powershell
uv run --no-sync --project backend python -m researchflow.tests.mcp_stdio_probe --output docs/researchflow/evidence/stage-2.4-mcp-cache-2026-11-25.json
```

文件已存在，重跑需新文件名。协议矩阵仍为一个 pytest 集成用例，已包含在 237 中。历史证据保持对应版本快照，不能把不同矩阵的 HTTP 数直接计算成缓存性能提升。没有测量真实命中率、Token 降幅或线上时延；缓存命中不等于省去模型决策或工具调用。

2.4 当时真实论文/模型请求为 0，没有新增依赖、改锁文件、上游核心、真实配置或重启服务，未重新验收当前 Gateway/UI 的缓存行为。2.4 完成后停止；随后收到继续指示，2.5 记录见下节。

理解检查：为什么成功的空检索可以缓存，却不能把超时缓存为空结果？为什么缓存键不能将 query 全部转小写、再折叠引号内部的空格？

## 2.5 标识规范化与保留来源的去重（2026-11-25）

上轮答案：成功空检索代表查询成功且没有匹配，可以短时缓存；超时代表没有取得可靠结果，不能缓存成空列表。检索表达式的大小写、引号和内部空格可能影响含义，缓存键不擅自改写。本轮处理的是具有独立规则的标识比较键，仍不改查询表达式、详情请求或缓存键。

### 规范化不等于修改原始事实

阅读 `research/identifiers.py::normalize_doi()` / `normalize_arxiv_id()` / `title_key()`，再读 `research/dedup.py::deduplicate_papers()`。比较键只用于分组；Paper.paper_id、doi、url、pdf_url、标题及其他元数据不被改写，也不生成原来缺失的 DOI 或链接。

| 输入 | 比较策略 |
|---|---|
| DOI 裸值、doi: 前缀、doi.org/dx.doi.org URL | 移除已识别包装；URL 路径解码一次；仅折叠 ASCII A–Z |
| DOI Unicode、尾部标点 | 不做 Unicode casefold/NFC/NFKC，不猜测删除句点或括号 |
| arXiv 裸值、arXiv:、abs/PDF URL | 提取作品 ID 与独立的版本号；保留版本区别；识别现代与旧式分类 ID |
| 其他来源 paper_id | 只在完全相同 source 内按原 ID 比较，不将“长得像 arXiv”的其他源 ID 自动解释成 arXiv |
| 标题 | NFKC、casefold、空白折叠仅产生候选提示，绝不单凭标题自动合并；没有模糊相似度算法 |

DOI 的等价比较只忽略 Basic Latin 大小写，不忽略所有 Unicode 大小写；arXiv 不带版本号表示最新版，具体版本有独立引用意义。依据为 [DOI Handbook](https://www.doi.org/doi-handbook/DOI_Handbook_Final.pdf) 和 [arXiv 标识文档](https://info.arxiv.org/help/arxiv_identifier.html)。因此 `10.0000/Á` 与 `10.0000/á` 不会因 Unicode casefold 被误合并，arXiv `v1`、`v2`、未指定版本也不静默归为同一具体版本。以上 DOI/ID 示例和测试记录均为合成样例，不表示真实注册论文。

normalize_doi 的本地识别子集为 `10.` + 至少四位数字 + `/` + 非空可打印后缀；输入超过 2048 字符不生成键。这是本项目输入边界，不是 DOI 国际标准的完整语法或长度上限。合法名字可能超出本实现范围，且正则匹配不能证明注册或指向同一真实文献，参见 [Crossref 对 DOI 正则覆盖限制的说明](https://www.crossref.org/blog/dois-and-matching-regular-expressions/)。

URL 只接受指定解析域名及 HTTP(S)/默认端口，无用户名密码，拒绝 query/fragment 或无效转义，避免截断不明确的标识；不访问这些地址。DOI URL 解码一次，裸 DOI 的 `%xx` 不解码。arXiv 的月份、序号宽度和历史/现代形式按本地识别规则检查，旧式 archive 规范为小写、两字母分类为大写；不验证 archive 是否存在或论文是否发布。不能识别只表示“没有可靠比较键”，不会据此伪造新 ID。

### 分组、冲突与来源

`deduplicate_papers()` 对输入重新校验/复制，并按共享 DOI、arXiv 作品 ID或同源 ID 建立连通分量。随后检查整个分量：多个不同 DOI、多个不同 arXiv 作品 ID、不同/未指定的 arXiv 版本都会阻止自动合并。这样不会因为先看到某条记录就任意决定后面记录的归属。

例如 A 提供 DOI=X，B 提供 DOI=X 和 arXiv=Y，C 提供 DOI=Z 和 arXiv=Y；仅做传递合并会把 X/Z 混在一起。本实现将整组保留为独立记录并报告原因，不做贪心合并。冲突表示不能安全自动判断，不等于断言元数据错误；该保守策略可能保留重复项，包括冲突分量中原本相同的子记录，尚未通过真实数据评测去重准确率。

DedupReport 保存每组的原输入索引、全部原始 Paper 成员、matched_by、issues 及标题候选组索引。组按首次出现位置排列，代表记录就是首个成员；不会将第一条的标题与第二条的 DOI 拼成一个未被任何来源实际提供的新对象。不同源的成员继续保留各自 source/paper_id。后续多源汇总若需继续合并，应保留完整成员和标识证据，不能把代表记录当作全部来源事实。

单批最多 500 条，空输入合法，超量明确失败。比较模块可处理多来源 Paper，但不会把多源成员塞入要求单一来源的 PaperSearchResult。当前真实检索仍只有 arXiv，跨来源测试使用 fixture_catalog_* 合成记录；没有实施 OpenAlex API 或其他多源请求。

### 接入现有 MCP

`providers/deduplicated.py::DeduplicatingAcademicProvider` 放在缓存外，当前默认链路为：

```text
MCP → 去重包装 → 缓存包装 → arXiv（分页/重试/gate）
```

缓存保存原始完整成功结果，冷/热读取都执行去重。去重产生的 warnings 不会让内部缓存放弃缓存；移除重复后可能少于 limit，不额外发请求补满。默认搜索保留每组首条元数据，以固定计数文案提示移除数量或保留的冲突/版本候选组；不在提示中回显原始 DOI、标题或查询。标题候选仅存在于详细报告，不能推动 MCP 自动删记录。

详情方法、失败和取消继续委托，关闭沿原生命周期链释放资源；不新增工具或修改输入/成功输出 schema。详细多来源分组报告是 Python 模块接口，未作为新字段加入现有 MCP 单源 envelope。默认工厂已接入新包装；仅自定义 provider_factory 的调用方需自行选择是否包装。

### 验证与阶段位置

基线 **237 passed in 5.82s**；最终 **302 passed in 5.10s**，Ruff lint/格式通过，26 个 Python 文件已格式化。新增 65 个规范化/去重用例，覆盖 DOI ASCII/Unicode 差异、百分号与标点、URL 边界、历史/现代 arXiv ID、版本、跨来源与同源 ID、标题候选、传递桥接与输入顺序、元数据不拼接、输入不修改、批量边界、缓存外去重和失败/取消传播；默认工厂测试扩展为缓存和去重一起验收。

独立证据：[stage-2.5-mcp-dedup-2026-11-25.json](../docs/researchflow/evidence/stage-2.5-mcp-dedup-2026-11-25.json)。实际 stdio 共 47 次调用：23 成功、24 预期错误，46 次模拟 HTTP。新场景的三条重复记录缩为一条，两次读取仅一次 HTTP；同标题不同 ID、不同版本各保留两条。缓存 hit=6、miss=32、read_failures=2、writes=15、write_failures=2；provider 操作峰值 2、HTTP handler 峰值 1、关闭均归零。

同一文件中的 offline_dedup_example 完全在本地执行：4 条合成记录分为 2 组、移除计数 2，第一组保留三个来源的全部成员，另一条同标题不同 DOI 记录仍独立。该例不是多源 MCP 或真实论文验收。协议矩阵仍是一个 pytest 集成用例，包含在 302 中，不把 47 次调用另算为 47 个用例。

```powershell
uv run --no-sync --project backend python -m researchflow.tests.mcp_stdio_probe --output docs/researchflow/evidence/stage-2.5-mcp-dedup-2026-11-25.json
```

文件已存在，重跑需新文件名，历史证据对应原快照。本轮没有真实论文/模型请求、依赖安装、锁文件/上游核心/真实配置改动或服务重启；长驻 MCP 可能仍运行旧代码，没有重新验收运行中 UI 的去重行为。测试数量与合成移除计数不代表线上准确率、召回率、Token 或性能提升。

2.1–2.5 的核心实现已在上述范围完成，仍未完成真实多源/整体线上可靠性验收。2.5 完成时用户明确选择“进入阶段 3（推荐，OpenAlex 后置）”；随后按轮次执行下述 3.1/3.2，没有将 OpenAlex 记为已实现。

理解检查：为什么同标题不能作为自动合并的唯一依据？为什么去重代表记录不能随意拼接不同来源的标题、DOI 和版本信息？

## 3.1 最小科研 Skill 包与离线发现

新增 [researchflow-literature-research](../skills/public/researchflow-literature-research/SKILL.md)，包含研究流程、引用规则和报告模板四份 Markdown，使用现有 Academic MCP 两个工具。它是项目源码中的 public 类别 Skill，不是安装到本机 Codex 的技能，也不是发布到互联网。

默认工作指引为最多 3 次检索、每次 limit=5、保留最多 10 条候选、最多 5 次详情；这是模型指引，不是新增硬预算。引用规则要求可追溯字段自查；3.1 时尚无代码核验器，3.2 已实现独立程序，尚未接入 Skill，不能声称真实 Agent 已执行。

实际源码、公共/用户/legacy 路径区别、frontmatter、元数据按需发现与验证记录见 [SKILL_GUIDE.md](../docs/researchflow/SKILL_GUIDE.md)。独立证据为 [stage-3.1-skill-discovery-2026-11-25.json](../docs/researchflow/evidence/stage-3.1-skill-discovery-2026-11-25.json)。

3.1 当时 303 个离线测试通过，Ruff lint/格式通过。探针使用原生解析器、Storage、内存启用/禁用/失败配置、SkillCatalog 和一次实际 describe_skill 元数据调用；真实配置/用户状态与网络均受审计保护，实际访问尝试为 0。Skill 探针没有学术工具或模型请求；整套回归仍包含既有合成 MCP 调用。没有激活运行中的 Skill、改真实配置或重启服务。

## 3.2 独立引用核验器

新增 research/citations.py：正文编号映射到结构化参考文献，再映射到独立传入的 Paper 证据；检查未知/重复编号、未知/重复证据 ID、缺失 URL、对应元数据和正文映射。输入有大小/条数上限，未知字段或非法数字拒绝；普通单编号和围栏/行内代码有明确语法边界。

详细契约、字段比较、原理/源码、CLI 命令及限制见 [CITATION_CHECKER.md](../docs/researchflow/CITATION_CHECKER.md)，合成输入见 [citation-check.synthetic.json](../docs/researchflow/examples/citation-check.synthetic.json)。输出 passed / passed_with_warnings / failed；CLI 退出码分别为 0（含警告）、1，文件/输入错误为 2。程序只检查与所给证据的一致性，四项来源真实性/语义支持/链接可达性/阅读全文标记始终为 false。

最终整套 **375 passed in 13.71s**，新增 72 个离线用例；Ruff lint 通过、31 文件格式检查通过。[stage-3.2-citation-check-2026-11-25.json](../docs/researchflow/evidence/stage-3.2-citation-check-2026-11-25.json) 保存 13 个合成场景、三个实际 CLI 退出码和源码哈希，不是真实文献/模型评测。未更改 Skill 包、MCP 工具、依赖/锁文件、真实配置或服务。本轮仅完成 3.2 后停止，下一子任务 3.3 接入实际执行路径。


## 3.3 最新进展

3.3 已完成任务书允许的独立评测器路线，382 个离线测试通过；报告、证据、检查结果与哈希清单已生成，实际正常/错误产物已保存。此前“下一步 3.3”描述为历史停止点。当前下一步为 3.4 真实任务与初步对照，未执行 Agent 自动强制核验或沙箱脚本安装。详见 [报告产物核验入口](../docs/researchflow/REPORT_EVALUATION.md)。


## 2026-11-26 当前进度

3.4及阶段3最小范围验收已完成：R2两组真实任务成功、原稿字段检查通过、有Skill组四资源读取已证实，坏引用注入被检测；摘要抽检问题和独立修订稿分开保留。此前待执行/待授权/失败停止点为历史记录。下一步等待确认进入阶段4，详情见 [实际结果与边界](../docs/researchflow/STAGE_3_4_R2.md)。


## 4.1 任务记录与只读快照适配

新增 observability/records.py 与30个测试；完整414离线测试通过。仅将原生run身份、状态、装配模型与报告计数映射到TaskRecord，未验证指标保持null，未创建正式评测集或触发模型任务。JSON Schema、四条历史迁移样例、CLI与原理见 [OBSERVABILITY.md](../docs/researchflow/OBSERVABILITY.md)。


## 4.2 最终消息归属与对账

新增observability/reconcile.py和54测试。按langchain_run_id去重，只用metadata.usage逐类别对账，不加父消息累计值或流式片段。四条历史真实记录用量匹配，成功轮工具6/4；失败轮缺结果工具数仍为null。468离线测试通过。真实多Agent未验，重试/时延/成本/质量仍未知，详见 [USAGE_RECONCILIATION.md](../docs/researchflow/USAGE_RECONCILIATION.md)。


## 4.3 六题冒烟目录与人工评分准备

新增evaluation/contracts.py、runner.py、六题source-pinned目录与0/1/2分锚点；492离线测试通过。入口仅验证case readiness并运行坏引用/模拟故障组件检查，不给Agent质量评分。人工基准待按任务书确认，详见 [EVALUATION.md](../docs/researchflow/EVALUATION.md) 和 [六题卡片](../docs/researchflow/SMOKE_RUBRIC.md)。

## 4.4 真实执行/取消与汇总

新增evaluation/execution.py、live_runner.py和reporting.py；首批A01/A03两题两组四次成功运行，另一次真实预期取消已确认，单调时延/用量/原始回答与CSV/Markdown留存。518离线测试通过，人工质量/价格和剩余题目仍待后续，不代表完整MVP或阶段4验收。详见 [EXECUTION.md](../docs/researchflow/EXECUTION.md)。

## 4.5 剩余冒烟题适配

四题八次真实执行、独立组件检查与限制见[REMAINING_CASES.md](../docs/researchflow/REMAINING_CASES.md)。

## 4.6 人工质量评阅

[HUMAN_REVIEW.md](../docs/researchflow/HUMAN_REVIEW.md)：已归档运行的评阅材料生成、空模板与绑定原答案的人工记录导入。

## 4.7 真实运行描述性图表

[DESCRIPTIVE_FIGURES.md](../docs/researchflow/DESCRIPTIVE_FIGURES.md)：从归档任务导出图数据、PNG/SVG及按批次描述统计，明确缺失/控制和归因边界。

## 4.8 MVP验收核查

[MVP_AUDIT.md](../docs/researchflow/MVP_AUDIT.md)：现有证据、人工质量与Agent恢复缺口、后续验证的范围和判定标准。

## 4.9 离线恢复验证准备

[RECOVERY_FIXTURE.md](../docs/researchflow/RECOVERY_FIXTURE.md)：受限模拟HTTP/stdio夹具、原始协议证据与错误后轨迹结构检查。

## 4.10 本地图真实模型故障后行动

[LOCAL_RECOVERY.md](../docs/researchflow/LOCAL_RECOVERY.md)：DeepSeek真实输入/输出、生产错误路径、单样本提示引导继续证据与原生Gateway边界。
