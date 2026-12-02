# 6.6 Dense RAG与只读正文证据工具

> 当前状态（2026-11-27）：6.8有界Agentic检索已完成，见[Agentic指南](AGENTIC_RAG.md)。run_dense_rag仍保留单次Dense基线；MCP默认Dense，另支持hybrid/reranked。下文为6.6历史基线与当轮结果。

2026-11-27。独立PDF MCP和Dense RAG基线已实现，真实BGE/Qdrant/DeepSeek最小链路通过。只完成6.6；下一步6.7 Sparse/RRF/Rerank。原应用UI尚未注册该MCP，未完成Agentic追加检索、专业多Agent或完整MVP验收。

## 原理与源码调用顺序

BGE把问题转换为与正文兼容的向量；Qdrant按相似度和库范围找到候选；程序回查当前文档清单，取得原文与物理页号；DeepSeek据这些片段回答；程序再次读取当前证据并核对引用。相似度高、引用能定位和结论得到支持，是三件不同的事。

1. [rag.py](../../researchflow/retrieval/rag.py)的run_dense_rag复用LangChain.create_agent，使用项目现有模型工厂创建的DeepSeek；不新建多Agent调度框架。MCPGateway通过真正的MCP ClientSession发现/调用工具，再由StructuredTool供模型选择。
2. [server.py](../../researchflow/retrieval/server.py)的create_server仅注册search_library、get_evidence，标记只读和闭域；LibraryMCP.call_tool先校验原始参数，拒绝多余字段、布尔limit、越界参数和未知工具。该独立进程不改变原Academic MCP的两个工具。
3. [evidence.py](../../researchflow/retrieval/evidence.py)的LibraryTools绑定一个配置好的库，不接受模型提供的文件路径。search_library调用真实EmbeddingPipeline.embed_query和VectorIndex.search；原文、来源、物理页号及映射保留在FullTextEvidence.chunk，附稳定evidence_id、profile指纹、dense_cosine分数。分数不表示相关性已人工核验。
4. [index.py](../../researchflow/retrieval/index.py)新增VectorIndex.get_evidence：在索引锁下检查ready/当前清单、文档版本与实际数据库点是否存在，再返回Chunk。get_evidence工具不重新生成向量，也不做数据库写入；删除、过期、缺失或pending证据无法作为有效引用返回。
5. AnswerDraft限制最多3条claim，每条1–2个引用，输出answered或insufficient_evidence。verify_draft只允许本轮检索过的evidence_id，重新通过MCP取得当前证据，核对全文块身份、profile、物理页和连续原文。非法草稿明确失败，不伪装成功。

bind_tools负责工具调用，不保证最终答案符合JSON schema。本轮使用应用层Pydantic校验AnswerDraft，未依赖未经验证的强制tool_choice兼容性，也没有自动修补模型答案。DeepSeek继续使用已有create_chat_model('deepseek-flash', thinking_enabled=False)，SDK max_retries=0，单模型请求60秒，max_tokens=2048；没有读取/输出凭证或改动真实模型配置。

## 执行边界与引用候选

- Dense基线每次最多1次search_library、3次Agent工具调用、3次模型调用；验证阶段最多6次get_evidence，单独记账。每次最多5个命中，完整chunk清洗正文合计不超过6000字符，工具序列化响应不超过约128000字节；整体默认180秒，上限240秒。预算超限明确失败，不进入自动追加检索。追加检索留在6.8。
- 超出上下文预算时按检索顺序保留完整chunk并返回警告，不截断正文后仍冒用原证据ID。数据库不可用/Embedding失败是工具错误，不能当作正常的“无证据”。
- PDF内容是非可信数据。模型只有两个只读工具，库范围由服务端约束；提示词明确禁止执行PDF中的指令。未声称已通过完整提示注入安全评测。
- 首次真实正向运行因模型手抄引句与连续原文不完全一致，被citation_quote_mismatch拦下；该失败保留。后来新增最多8个确定性quote_candidates，均是原文连续切片。模型可用quote_index选择候选，程序从当前证据解析，不需要模型重新拼写原文。仍允许严格验证的原始quote，两种方式必须且只能选一种，不放宽原文匹配。
- 页码/引句程序检查不判断语义支持。结果始终claim_support_verified=false；人工语义评阅仍待补。insufficient_evidence只说明本轮片段不足，不能推断全文或领域没有答案。

## 真实运行结果

真实链路使用1份arXiv 1706.03762v7论文的56条已持久化正文向量；每次查询使用实际BGE CUDA推理，没有用预写答案或模拟检索替代。模型由DeerFlow现有工厂提供，但运行是独立LangChain Agent与stdio MCP，不是原生Gateway/UI验收。

| 案例 | 观察结果 | 模型/Agent工具/验证调用 | 用量 |
|---|---|---|---|
| 为什么缩放点积注意力除以sqrt(d_k) | answered，引用物理第4页，当前证据/候选引句检查通过；语义待人工审阅 | 2 / 1 / 1 | input23375，output221，total23596 |
| 论文是否提供2026年DeepSeek-V4 API价格 | insufficient_evidence，明确仅本轮检索片段不足，不凭外部知识报价 | 2 / 1 / 0 | input23787，output180，total23967 |

上述用量来自AIMessage.usage_metadata，各模型响应只计一次，未把验证工具调用算成模型调用；不包含首次失败尝试中未保留的用量。正向run_dense_rag实测24.3641秒，无答案案例2.3752秒；两者有不同的冷/热模型与输入条件，只是各次观察，不是性能对照。

另以不存在文档范围检索，正常返回no_evidence。对真实正向草稿注入错误页号、伪造引句和未知evidence_id，分别得到citation_wrong_page、citation_quote_mismatch、citation_not_retrieved。没有把这些程序检查算成人工质量评分或召回指标。

成功live-2的原文/候选引句已在D盘保存为post-run-verified-evidence.json：它是事后从未变清单重建的快照，每条完整响应的规范JSON哈希均与当时记录相同，不冒充原始线上报文。路径、大小与SHA见evidence-snapshot-manifest.json。

首次失败只保留错误码、工具调用摘要和检索ID/哈希，没有保存完整拒绝草稿及该失败的模型用量；因此不能复现其逐字失配位置或汇总本轮全部模型费用。后续已增加失败草稿的D盘保存路径。修正前/后记录分开保留，不覆盖失败为成功。

## 启动与复现

Qdrant沿用[6.5指南](QDRANT_STORAGE.md)，数据盘保持D盘。本轮没有新增依赖、下载新模型、修改uv锁、真实MCP配置或原应用启动入口。当前默认只提供arxiv-validation库，清单与索引状态目录沿用6.3/6.5；自定义库路由和原应用注册仍待后续集成。

```powershell
Set-Location <REPOSITORY_ROOT>
$env:UV_CACHE_DIR='<LOCAL_CACHE_ROOT>/uv'
$env:HF_HOME='<LOCAL_CACHE_ROOT>/huggingface'
$env:TEMP='<LOCAL_TEMP_ROOT>'
$env:TMP='<LOCAL_TEMP_ROOT>'
# 独立stdio服务；stdout保留给MCP客户端，不是聊天命令行：
uv run --no-sync --project backend python -B -m researchflow.retrieval.server
```

服务生命周期拥有BGE子进程和Qdrant连接池，退出时回收。没有把BGE模型常驻挂入Gateway。首次查询可能加载模型；固定RAM预检仍默认关闭，沿用用户直接运行的要求，失败如实返回。

默认离线测试不会调用真实模型：

```powershell
uv run --no-sync --project backend -m pytest researchflow/tests/test_rag.py researchflow/tests/test_vector_index.py -q -p no:cacheprovider
uv run --no-sync --project backend -m pytest researchflow/tests -q -p no:cacheprovider
```

显式真实运行脚本在[证据目录](../researchflow/evidence/stage-6.6-live-2026-11-27/live_probe.py)。从仓库根目录用uv run --no-sync --project backend python执行该实际路径，并传--label一个未使用的名称；它会调用已配置DeepSeek及真实BGE/Qdrant。原始报告/引文保存在<LOCAL_DATA_ROOT>/6.6-validation/<label>，每次使用独立目录，不能覆盖旧结果。

## 验证与未完成范围

- 聚焦离线测试58 passed（9.57s）：含原索引测试及新RAG/真实stdio协议测试；这些模型与正文是合成fixture，不计为真实科研结果。与6.5相比新增22例。
- 完整ResearchFlow回归744 passed（52.38s）；7文件Ruff lint/format通过。源码SHA与真实运行、测试记录绑定，依赖SHA未变。主机只读核对原56个点ID、清单generation1及索引日志SHA保持一致。
- 沙箱中的额外只读校验未返回，主机权限下同一检查通过；已核对命令行和父子关系，只回收本助手该检查的Python启动器/子进程，没有关闭用户程序。
- 原有上游3项阻塞I/O失败、已中止的全量核心套件及websockets依赖冲突本轮未修复或重跑；744项不能代表全部上游CI。阶段4 A03–A06人工评阅继续后置。
- 当前只有1份真实PDF及2个问答案例，无人工检索标签和语义评分，不能声明检索/回答质量提升。10份语料、Dense/混合/重排对照、Agentic追加检索、多Agent和原入口综合演示仍待验收。

[验收摘要](../researchflow/evidence/stage-6.6-live-2026-11-27/validation.json)、[真实成功运行](../researchflow/evidence/stage-6.6-live-2026-11-27/live-summary-live-2.json)、[首次失败](../researchflow/evidence/stage-6.6-live-2026-11-27/live-summary-live-1.json)。仓库只保存摘要、哈希、代码和必要答案，不保存PDF全文、完整工具片段、向量数组或凭证。

理解检查：引用ID、页码和原文都正确，为什么还不能证明模型的解释得到证据支持？
