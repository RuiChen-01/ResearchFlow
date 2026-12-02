# ResearchFlow：基于 DeerFlow 的多智能体科研文献分析平台

ResearchFlow 在 [DeerFlow](https://github.com/bytedance/deer-flow) 上扩展学术检索、PDF 知识库和带页码证据的研究报告。复用上游 Gateway、LangGraph/LangChain Agent Runtime、MCP、Skill 与前端，领域实现位于 `researchflow/`。

当前为**本地演示版**：已实际验证 Crossref 题录、PDF 正文检索、两个专业 Agent 的原生委派、引用回读、中文报告及取消清理。完整人工质量验收和干净环境部署仍待完成，不宣称检索收益或科研结论已被自动证明。

## 功能

- **学术检索**：可显式选择 arXiv 或 Crossref，保留来源；有限重试、并发控制、TTL 缓存和 DOI/arXiv 保守去重。当前本地演示使用 Crossref；2026-12-03 实测 arXiv 官方 API 及 MCP 搜索、详情均成功。
- **PDF 知识库**：有界解析、物理页码、原文映射与版本化分块；可选紧间距解析策略，字体乱码保留并提示。
- **持久化 RAG**：本地 BGE-M3、Qdrant、Dense/BM25/RRF/Rerank，返回正文、版本和页码。主题演示验证了 Dense/Hybrid；不能将其他语料上的重排验证当作本主题效果结论。
- **多智能体协作**：Lead 委派文献题录和全文证据两个专业 Agent，限制工具、库范围和调用预算，校验真实回传、引用及诚实降级。
- **可读报告**：先验证结构化结果和当前正文证据，再生成中文 Markdown；原始 JSON 保留，显示成功不等于语义已由专家确认。
- **评测与测试**：包含合成夹具、边界/错误/取消测试及独立评测器。依赖私有历史档案的用例在档案缺失时明确跳过，公开仓库不携带开发日志、人工意见或阶段快照。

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
| `backend/`、`frontend/` | 完整 DeerFlow 后端框架与前端 |
| `researchflow/providers/`、`reliability/` | 学术源和可靠性组件 |
| `researchflow/retrieval/` | PDF、分块、向量索引、检索及证据工具 |
| `researchflow/collaboration/` | 角色契约、会话隔离、宿主接线与报告展示 |
| `researchflow/evaluation/`、`observability/` | 评测和任务级记录组件 |
| `researchflow/tests/` | 测试代码与公开合成夹具 |
| `skills/public/researchflow-literature-research/` | 科研流程 Skill |

## 依赖、配置和启动

需要 Python 3.12+、uv、Node.js 22+、pnpm；向量库使用 Docker 中的 Qdrant。本地 BGE 适配器验证的是 NVIDIA CUDA/FP16 路径；模型权重、论文和索引需要单独准备。依赖以 `backend/pyproject.toml`、`backend/uv.lock` 和前端锁文件为准。

1. 按[上游中文说明](README_zh.md)及[安装说明](Install.md)准备环境。
2. 按 [ResearchFlow 配置与启动](docs/guide/researchflow-setup.md)设置模型、MCP、插件及三个角色。
3. 使用环境变量或被 Git 忽略的本机配置保存凭证。仓库示例不含账号、真实密钥或个人目录；占位符必须替换。
4. 入口为 `http://localhost:2026`。源码接线需要同时保留仓库根与 `backend` 的 Python 导入路径；不能把单独 Academic MCP 启动当作整套应用已接好。

公开仓库不含运行中的知识库。现有入库接口及接线边界见[架构与维护说明](docs/guide/researchflow-architecture.md)，目前没有经过干净环境验收的通用一键数据初始化器。

## 测试

从仓库根目录、使用已经准备好的后端环境执行：

```powershell
uv run --no-sync --project backend python -m pytest researchflow/tests -q
```

默认测试不应访问真实模型或学术网络。历史档案相关跳过不能计为测试通过，也不能将合成测试结果当作在线调用或质量评分。真实服务与模型实验必须单独启用。最近开发环境的完整回归记录与本次公开快照的针对性检查分开记账，详见[交接说明](docs/guide/researchflow-handoff.md)。

## 当前边界

本地主题演示围绕单目标多任务优化，只有单篇 MSOET 的窄问题报告，不是完整系统综述。PDF 公式、图表、字体编码与语义质量仍需原页复核；流式草稿可能暂时显示 JSON。没有宣称 OpenAlex/GitHub MCP 或 MySQL/Redis 持久化缓存已完成。不要将原生任务 completed、引用结构通过或向量相似度当作科学结论正确的证明。

## 上游与许可证

本项目为 DeerFlow 二次开发。保留完整上游源码、[MIT 许可证](LICENSE)、Bytedance 与 DeerFlow Authors 版权声明，以及原有第三方许可证/署名。上游文档见 [README_zh.md](README_zh.md)，引用和贡献要求以保留的上游说明为准。模型权重、论文和第三方资源遵循各自许可，不因本仓库 MIT 许可而自动取得再分发许可。

发布版本不含 `.env`、实际 YAML/JSON 配置、账号数据、模型、PDF、数据库、向量索引、日志、进度文档或阶段证据。完整历史开发记录仍保存在开发者本机。
