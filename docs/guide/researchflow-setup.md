# ResearchFlow 配置与启动

这是源码接线说明。先依照根目录 Install.md 准备 DeerFlow，再合并 ResearchFlow 示例。没有在全新机器上验证一键安装，不复制开发者的私有环境或账号。

## 1. 环境与模型

依赖由 backend/pyproject.toml、backend/uv.lock 及前端 pnpm 锁文件管理。使用上游安装步骤，保留原模型配置；另配置一个支持工具调用的模型，命名为researchflow-model，建议沿用本项目验证过的有界设置：max_retries=0、timeout=60、max_tokens=3072、temperature=0。具体提供商类、模型名和密钥变量按config.example.yaml填写，不将模型名当作永久不变的服务规格。

本地Embedding额外使用已锁定的uv依赖组；在仓库根安装：

```powershell
uv sync --project backend --group researchflow-embedding
```

它不是独立pip项目；该命令不下载模型权重，也不证明CUDA驱动可用。BGE-M3固定修订见researchflow/retrieval/bge.py，重排模型固定修订见researchflow/retrieval/reranker.py；模型目录和权重哈希必须匹配代码。

模型密钥只放本机环境或被忽略的.env。根目录config.yaml、extensions_config.json均不能提交。不要在示例、终端输出、研究报告中打印密钥。

## 2. 连接学术与全文MCP

参考[无凭证MCP示例](../../researchflow/config/extensions.researchflow.example.json)，逐项合并到本机extensions_config.json；所有`${...}`在该示例中表示需要手工替换的占位符，不保证配置系统会自动展开。示例默认禁用，路径和资源准备好后再启用。

Academic通过RESEARCHFLOW_ACADEMIC_PROVIDER显式选择crossref或arxiv，未设置默认arxiv；未知值失败，不静默换源。Crossref只接受普通文本查询与DOI详情；arXiv支持其字段/布尔语法。出版日期与首次提交日期不是同一口径，缺完整日期保持null。

先单独验证Academic协议入口，可使用准备好的后端环境：

```powershell
$env:RESEARCHFLOW_ACADEMIC_PROVIDER = "crossref"
uv run --no-sync --project backend python -B -m researchflow.server
```

这是stdio MCP服务，会等待客户端JSON-RPC，并非网页服务。真正的MCP客户端须在子进程env显式传该变量，不能假设所有父进程变量会被继承。

全文端使用researchflow.retrieval.server。PDF只从可信本地目录导入，模型和数据必须放Git仓库外；RESEARCHFLOW_LIBRARY_ID、RESEARCHFLOW_LIBRARY_ROOT及RESEARCHFLOW_INDEX_ROOT要与实际创建的库一致。BGE模型目录需要包含代码指定修订子目录；重排权重另依reranker资产清单准备。不要替换模型文件后沿用旧向量索引。

Qdrant示例只绑定回环端口：

```powershell
docker compose -f researchflow/compose.qdrant.yaml up -d
```

语料初始化不是启动MCP自动完成的。现有接口为PdfImporter.parse、LocalLibrary.replace、EmbeddingPipeline.embed_chunks、VectorIndex.sync_document和SparseSnapshot.build；先保存来源、许可、字节哈希、解析策略、模型指纹及索引状态，再验证search_library/get_evidence。详见[架构说明](researchflow-architecture.md)。公开仓库不附论文、权重、生成向量或历史知识库。

## 3. 启用宿主扩展与角色

[宿主示例](../../researchflow/config/host.researchflow.example.yaml)是合并片段，不是完整config.yaml。替换绝对存储路径、模型名称和库ID，再合并plugins、extensions.middlewares及subagents.custom_agents。库ID须同时匹配PDF MCP与ResearchFlow插件。

插件仅注册task lifecycle；强制提示、工具边界和最终验收必须通过既有受信extensions.middlewares加载HostMiddleware，apply_to=both。不要改用上游观察性插件middleware贡献入口，否则关键拒收可能被隔离。配置改变后重启Gateway。

answer_claim_limit为operator设定的1至3整数，默认3；示例为2。它同时用于Lead/全文提示schema及宿主验收，不是自动理解任意用户自然语言条数要求。超限拒收，不截断或修补原答。

Lead配置见[角色示例](../../researchflow/config/lead.researchflow.example.json)。该JSON是AgentConfig示例，不是可直接POST的API请求体；通过上游当前用户的AgentStore或按认证API请求schema映射字段创建researchflow-lead，不直接写共享legacy目录，不在仓库创建账号。相关实现位于backend/packages/harness/deerflow/persistence/agents及backend/app/gateway/routers/agents.py。子角色名称需保持researchflow-literature和researchflow-fulltext，与代码工具策略一致。

## 4. 启动原应用

上游make dev用于原DeerFlow开发环境；独立ResearchFlow源码还必须能被Gateway及MCP子进程导入。Windows可以在后端终端明确设置路径，再从backend目录启动：

```powershell
$repository = (Get-Location).Path # 当前目录必须为仓库根
$env:PYTHONPATH = "$repository;$repository\backend"
$env:DEER_FLOW_CONFIG_PATH = "$repository\config.yaml"
$env:DEER_FLOW_EXTENSIONS_CONFIG_PATH = "$repository\extensions_config.json"
Set-Location backend
uv run --no-sync uvicorn app.gateway.app:app --host 127.0.0.1 --port 8001
```

其他系统按系统路径分隔符配置PYTHONPATH。固定工作目录或DEER_FLOW_HOME，避免相对数据目录变化导致登录数据看起来丢失。

另一个终端在frontend目录运行既有开发入口：

```powershell
node scripts/dev.mjs --port 3000 --hostname 127.0.0.1
```

按上游docker/nginx/nginx.local.conf准备Nginx统一入口2026，前端和代理的端口必须一致。若Windows保留端口导致绑定失败，可选择空闲端口并同步代理；本地开发曾使用3102，不要求所有部署照抄。浏览器使用localhost统一登录域。

修改MCP配置后通过原认证MCP缓存重置接口退役旧会话；不要将持久会话缓存误当为正在执行的子任务。重启前确认没有其他用户任务，勿按端口强杀不明进程。

## 5. 验证范围

公开单元测试与历史档案测试的关系见[交接说明](researchflow-handoff.md)。正常演示应实际取得题录、检索正文、回读当前版本引用，再显示验收后的Markdown。工具成功、原生completed、结构验收和人类语义质量是不同状态。不要把启动命令执行成功当作端到端研究通过。
