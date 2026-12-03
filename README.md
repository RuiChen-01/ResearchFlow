# ResearchFlow：基于 DeerFlow 的多智能体科研文献分析平台

ResearchFlow 在 [DeerFlow](https://github.com/bytedance/deer-flow) 上扩展学术检索、PDF 知识库和带页码证据的研究报告。复用上游 Gateway、LangGraph/LangChain Agent Runtime、MCP、Skill 与前端，领域实现位于 `researchflow/`。

**项目状态：本地演示版。**

## 功能

- **学术检索**：集成 arXiv 和 Crossref，支持论文搜索、详情查询与来源追溯，并提供结果缓存、文献去重、请求重试和并发控制。
- **PDF 知识库**：按物理页解析 PDF，支持原文定位与版本化分块。
- **持久化 RAG**：使用 BGE-M3 与 Qdrant，支持 Dense、BM25、RRF 融合和重排，返回正文、版本及页码。
- **多智能体协作**：Lead 委派文献题录和全文证据两个专业 Agent，管理工具权限与调用预算，并汇总结果和证据缺口。
- **可读报告**：校验结构化结果与引用证据后，生成带页码引用的中文 Markdown 研究报告。

## 架构

```mermaid
flowchart LR
    U[用户问题] --> G[DeerFlow Gateway / Lead]
    G --> L[文献 Agent]
    G --> F[全文 Agent]
    L --> A[Academic MCP: arXiv / Crossref]
    F --> P[PDF MCP]
    P --> Q[BGE-M3 + Qdrant]
    L --> V[回传及引用核验]
    F --> V
    V --> R[中文报告 / 明确证据缺口]
```

| 目录 | 用途 |
| --- | --- |
| `backend/`、`frontend/` | DeerFlow 后端框架与前端 |
| `researchflow/providers/`、`reliability/` | 学术源和可靠性组件 |
| `researchflow/retrieval/` | PDF、分块、向量索引、检索及证据工具 |
| `researchflow/collaboration/` | 角色契约、会话隔离、宿主接线与报告展示 |
| `researchflow/evaluation/`、`observability/` | 评测和任务级记录组件 |
| `researchflow/tests/` | 测试代码与合成夹具 |
| `skills/public/researchflow-literature-research/` | 科研流程 Skill |

## 依赖、配置和启动

需要 Python 3.12+、uv、Node.js 22+、pnpm，以及用于运行 Qdrant 的 Docker。本地 Embedding 使用支持 CUDA 的 NVIDIA GPU（FP16）；模型权重、PDF 语料与索引需自行准备。依赖版本以 `backend/pyproject.toml`、`backend/uv.lock` 和前端锁文件为准。

1. 按[上游中文说明](README_zh.md)及[安装说明](Install.md)准备环境。
2. 按 [ResearchFlow 配置与启动](docs/guide/researchflow-setup.md)配置模型、MCP、插件及三个 Agent 角色。
3. 在环境变量或本机 `.env` 中配置模型密钥，并替换示例中的路径与模型占位符。
4. 启动 Gateway、前端及 Nginx 后，访问 `http://localhost:2026`。

PDF 入库与索引构建流程见[架构与维护说明](docs/guide/researchflow-architecture.md)。

## 测试

离线测试覆盖参数边界、异常处理、引用核验和取消清理。从仓库根目录、使用已准备好的后端环境执行：

```powershell
uv run --no-sync --project backend python -m pytest researchflow/tests -q
```

## 实测指标

**RAG、耗时与 Token 测试日期：2026-12-03。** 环境：DeepSeek Flash、BGE-M3/CUDA、Qdrant、Python 3.12.12、RTX 4060 Laptop GPU（8 GB）。

### RAG：Recall@5

语料包含 **10 篇 PDF、719 个文本块**，共 15 个固定问题，四路检索各执行 15 次。相关性采用模型辅助评阅的四路 Top5 合并池标注；以下为 12 个有相关标注问题的**池内 Recall@5 宏平均**，另外 3 个无答案候选不进入分母。

| 检索方式 | Recall@5 |
| --- | ---: |
| Dense | 67.12% |
| BM25 | 54.70% |
| Hybrid（Dense + BM25 + RRF） | 55.12% |
| 重排（RRF + BGE cross-encoder） | 72.06% |

### RAG：实际检索延迟

对同一检索语料，Dense 与 Hybrid 各执行 15 次。缓存释放后的隔离条件下，**30/30 次成功**；以下统计覆盖查询向量化、检索、版本完整性检查和证据整理，不含 HTTP/MCP 传输。

| 检索方式 | 平均耗时 | P50 | P95 |
| --- | ---: | ---: | ---: |
| Dense | 4.99 秒 | 3.82 秒 | 9.18 秒 |
| Hybrid | 12.14 秒 | 12.13 秒 | 12.34 秒 |

统计包含首个 Dense 查询的模型懒加载耗时 **21.32 秒**；其余 14 次暖调用的 P95 为 **3.94 秒**。缓存未释放条件下的另一批调用成功 **0/30**，两种资源条件分别统计。

### Agent：任务成功率与 Token

使用 Crossref DOI 详情与单篇 MSOET 的本地 PDF 库，执行 **6 个双 Agent 任务**：4 个有证据问题、2 个限定范围内应拒答的问题，每题执行一次。

| 指标 | 实测结果 |
| --- | ---: |
| Gateway 正常结束 | 6/6 |
| **端到端任务成功率** | **5/6（83.33%）** |
| 平均任务耗时 | 39.28 秒 |
| 输入 Token | 187,378 |
| 输出 Token | 11,462 |
| **Token 合计** | **198,840** |
| 平均 Token／任务 | 33,140 |

成功标准：两个专业角色正常交付，报告验收、回答／拒答状态与运行清理符合任务要求，且无工具失败。Token 为宿主记录的 Lead 与子 Agent 累计用量，失败任务同样计入。

## 上游与许可证

本项目为 DeerFlow 二次开发，保留上游 [MIT 许可证](LICENSE)、Bytedance 与 DeerFlow Authors 版权声明，以及原有第三方许可证与署名。上游文档见 [README_zh.md](README_zh.md)。模型权重、论文和其他第三方资源遵循各自许可证。
