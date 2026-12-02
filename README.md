# ResearchFlow：基于 DeerFlow 的多智能体科研文献分析平台

ResearchFlow 是在 [DeerFlow](https://github.com/bytedance/deer-flow) 上扩展的科研文献研究原型，重点探索学术元数据检索、本地 PDF 知识库、持久化向量检索、RAG 引用定位和专业子 Agent 协作。项目沿用 DeerFlow 的 Gateway、Agent Runtime、MCP、Skill 与原有前端，并把领域逻辑放在独立的 `researchflow/` 扩展目录中。

> **项目状态：开发中。** PDF 解析、Qdrant 持久化、BGE 向量化、Dense/BM25/RRF/Rerank 检索和原生 SDK 子 Agent 能力已有实现与局部验证。当前 6.11 单/多 Agent 评测仍在进行：最近一次 C01 冒烟中，单 Agent 结构化回答通过；多 Agent 子报告被校验器拒绝后诚实降级。正式六题对照、人工答案/检索评阅及原 UI 综合验收尚未完成。不要把本仓库描述为已经通过完整 MVP 验收。

## 功能

- Academic MCP：异步 arXiv 元数据查询、有限重试、并发控制、TTL 缓存和保守去重。
- 科研 Skill 与引用检查：提供研究流程、报告模板和基于检索证据的结构/字段核对。
- PDF 与 RAG：按物理页提取和分块，通过真实 Embedding 写入 Qdrant；检索路径包括 Dense、BM25、RRF 融合及重排，并返回可定位的正文片段。
- 多 Agent：复用 DeerFlow 原生 Lead 与 task 子 Agent 机制，划分文献元数据和全文证据职责，核验回传报告与引用结构。
- 评测：记录固定语料、查询、运行状态、工具调用、用量和耗时；缺失人工标签的质量指标保持未评，不伪造质量结论。

## 架构与目录

```text
DeerFlow Gateway / Agent Runtime
  ├── Academic MCP ── arXiv 元数据
  ├── ResearchFlow Skill
  └── ResearchFlow 子 Agent
        ├── 文献题录工具
        └── PDF MCP ── BGE Embedding ── Qdrant
                         └── Dense / BM25 / RRF / Rerank

researchflow/       领域代码、检索与离线测试
skills/public/      ResearchFlow 科研 Skill
docs/guide/         按主题整理的设计和使用说明
```

## 技术栈与依赖

- DeerFlow 2.x、Python 3.12+、uv、LangGraph/LangChain、FastMCP。
- 原有 Web 前端使用 Node.js 22+ 与 pnpm。
- PDF 解析及文本分块复用仓库依赖；向量存储使用 Qdrant，Embedding 使用本地 BGE-M3。重排器资源由代码中的固定资产清单管理。
- Python 依赖及锁定版本见 `backend/pyproject.toml` 和 `backend/uv.lock`。首次准备环境应遵循 DeerFlow 上游 `Install.md` 与主 README；不要为了 ResearchFlow 擅自重建整套上游环境。

## 配置

1. 按上游说明准备运行环境，并从模板创建本机配置：根目录 `config.example.yaml`、`.env.example` 和 `extensions_config.example.json`。
2. 模型 API 密钥仅通过本机环境变量或被忽略的 `.env` 配置；不要将真实密钥写入 YAML、JSON、Skill、命令历史或 Git。模型提供商、模型名及变量名以本地 DeerFlow 配置模板为准。
3. 学术 MCP 示例位于 `researchflow/config/academic.windows.example.json`，默认禁用，需按本机 Python 路径调整后再启用。
4. 本地 Qdrant 示例位于 `researchflow/compose.qdrant.yaml`，仅绑定回环地址 `127.0.0.1:6333`。启动向量功能前需准备 Qdrant 与 BGE 模型文件；PDF、向量库数据和模型缓存应存放在本地数据目录，不提交仓库。

## 启动

先按 DeerFlow 上游文档安装依赖、准备本地配置，再从仓库根目录启动原有应用：

```powershell
make install
make dev
```

上游统一入口及 Docker 启动方法以 `README.md`、`Install.md` 和根目录 `Makefile` 为准。ResearchFlow 独立 Academic MCP 可按示例配置后使用：

```powershell
uv run --no-sync --project backend python -m researchflow.server
```

本地模型目录和语料目录可通过 `RESEARCHFLOW_BGE_MODEL_DIR`、`RESEARCHFLOW_RERANKER_MODEL_DIR`、`RESEARCHFLOW_DATA_DIR` 指定。默认位于用户缓存/数据目录；GPU模型依赖通过 `researchflow-embedding` 可选依赖组安装，当前锁定 PyTorch CUDA 12.8 wheel index，CPU 或其他CUDA版本环境需按设备选择适配安装来源。

Qdrant 可使用仓库 Compose 文件启动：

```powershell
docker compose -f researchflow/compose.qdrant.yaml up -d
```

ResearchFlow RAG/MCP 与评测目前有独立入口；它们尚未全部接入 DeerFlow 默认 Gateway/UI 配置。具体初始化语料、运行评测和已知限制请查看 `docs/guide/`。不要将上述命令视为完整原 UI 多 Agent 演示已经通过。

## 测试

ResearchFlow 离线测试示例：

```powershell
uv run --no-sync --project backend python -m pytest researchflow/tests -q
```

真实模型、外部学术 API、Qdrant 集成和人工评阅结果属于不同验证范围；运行某一测试套件不等于这些验收均已完成。执行结果与当前进度保存在本地开发记录中，发布版本应只附可公开且已审核的摘要。

## 上游、许可证与引用

本项目是 DeerFlow 的二次开发。根目录 `LICENSE` 保留上游 MIT 许可证及原作者版权声明；再分发时须一并保留许可证文本与版权/许可声明。ResearchFlow 新增代码同样随该仓库许可证分发，第三方模型、论文 PDF、模型权重及扩展资源各自的许可证仍需单独遵循。上游项目、商标和代码贡献归属不因本项目改名而改变。

- 上游项目：[bytedance/deer-flow](https://github.com/bytedance/deer-flow)
- 上游文档：[README](README.md)、[安装指南](Install.md)、[许可证](LICENSE)

公开发布前请再核对新增资源和第三方许可证。本仓库当前没有宣称 OpenAlex/GitHub 多源检索已实现，也没有宣称完整 MVP 验收通过。
