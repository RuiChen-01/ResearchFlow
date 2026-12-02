# 6.5 Qdrant持久化：实现与真实验收

> 后续状态（2026-11-27）：6.6独立Dense RAG已通过，见[当前RAG指南](DENSE_RAG.md)；下一步6.7。以下保留6.5实现与当时验证边界。

2026-11-27。独立Qdrant服务和数据库适配器已实现，复用6.4真实BGE向量验证了写入、检索、过滤、更新/删除和保留数据卷的容器重建。当前6.5完成；下一步6.6 Dense RAG与证据工具。尚未接入LLM回答或原应用检索工具。

## 技术原理与真实源码

- [qdrant.py](../../researchflow/retrieval/qdrant.py)的QdrantRest管理一个httpx.AsyncClient连接池。REST请求受单次时间、响应容量及分页/数量边界限制；HTTP错误只暴露稳定错误码，不返回服务器原文，不盲重试写操作。ensure_collection核对维度、Cosine及完整profile metadata，不兼容时拒绝。
- [index.py](../../researchflow/retrieval/index.py)的VectorIndex按library_id及完整EmbeddingProfile指纹隔离collection，并在所有点操作中再加范围过滤。point_id由库、模型空间、文档/版本和chunk生成确定性UUID，重复写入覆盖相同ID。
- sync_document读取并校验当前LocalLibrary清单与完整EmbeddingResult，先持久化pending，再分批写入、等待completed、清理旧ID、滚动核对ID集合，最后复查清单并标为ready。delete_document要求本地已有删除墓碑，清理后核对零记录，再标为deleted。
- search接受同profile的QueryEmbeddingResult与SearchOptions，强制库/模型范围，可加文档、版本和物理页号过滤。数据库返回ID和分数后，回查当前Chunk，核对generation、页码、完整chunk指纹和ID；返回SearchHit(chunk, score, dense_cosine)。正文/来源/页码来自本地受验证清单，数据库保存向量和定位metadata。
- 清单、索引日志、Qdrant是独立存储，没有跨存储事务。日志以fsync+原子文件替换持久化，进程内队列和OS文件锁防止本机索引并发覆盖；查询会拒绝pending/过期证据。文件工作放到线程，并在取消后等待自己启动的文件操作结束才释放锁。总操作预算包含排队，超时/取消后的写入可能已经部分生效，依靠日志和幂等重做恢复。

状态流为：清单校验 → pending → collection校验 → 分批upsert → 清理旧ID → 核对当前ID和清单 → ready。中途失败保留pending；重新提交当前完整EmbeddingResult恢复。删除完成是deleted。数据库collection丢失、日志不匹配等明确失败，不自动删库或伪装空检索成功。该保护依赖使用VectorIndex；直接调用原始数据库会绕过日志和证据检查。

## 部署与D盘位置

独立配置：[compose.qdrant.yaml](../../researchflow/compose.qdrant.yaml)。Qdrant v1.20.2固定到实际下载的镜像摘要`sha256:d277592721d2e3b73f9b797b53cf05e6a5bb2134f6d13fdbda4ca51782afbcac`，Linux/amd64。实际镜像展开大小282183595字节，不是网络下载字节数。

仅发布127.0.0.1:6333；原Gateway/前端/MCP配置保持。数据库使用命名卷researchflow_qdrant_data_v1，挂载/qdrant/storage。实际Docker Desktop设置CustomWslDistroDir为D:/chenrui/Documents/DockerDesktopWSL，数据VHD位于其disk/docker_data.vhdx；容器stat报告存储文件系统ext2/ext3。无需迁移全局数据盘，不直接bind mount Windows文件夹。

| 数据 | 实际位置 |
|---|---|
| Docker镜像与命名卷宿主数据盘 | D:/chenrui/Documents/DockerDesktopWSL/disk/docker_data.vhdx |
| 原文与当前清单 | <LOCAL_DATA_ROOT>/6.3-validation |
| 已生成BGE向量 | <LOCAL_DATA_ROOT>/6.4-validation |
| 必需的索引状态日志 | <LOCAL_DATA_ROOT>/6.5-validation/index-state |
| 独立验收夹具清单 | <LOCAL_DATA_ROOT>/6.5-validation/fixtures |

日志不是可随意删除的缓存。备份/恢复必须同时考虑原PDF、清单、向量及模型profile、索引日志和Qdrant数据；仅恢复数据库不能证明证据链已恢复。本轮未做整机断电、灾难恢复、备份导出或多机写入验收。

## 启动、停止与复现

本轮服务保持运行，restart策略为no。以后需要时从仓库根目录运行：

```powershell
Set-Location <REPOSITORY_ROOT>
docker desktop start
docker compose -f researchflow/compose.qdrant.yaml config --quiet
docker compose -f researchflow/compose.qdrant.yaml up -d
docker compose -f researchflow/compose.qdrant.yaml ps
# 停止该服务并保留命名卷：
docker compose -f researchflow/compose.qdrant.yaml stop qdrant
# 重新启动已停止的服务：
docker compose -f researchflow/compose.qdrant.yaml start qdrant
$env:UV_CACHE_DIR = '<LOCAL_CACHE_ROOT>/uv'
uv run --no-sync --project backend -m pytest researchflow/tests/test_vector_index.py -q -p no:cacheprovider
```

没有新增Python依赖，复用httpx0.28.1与Pydantic2.13.3；backend依赖文件和uv.lock保持本轮开始时的SHA。后续同步BGE环境仍按[BGE指南](BGE_EMBEDDING.md)显式包含可选组。

初始化入口为VectorIndex.sync_document(document_id, embedding)，需先在LocalLibrary建立合法文档清单并完成Embedding。正文/profile未变时可幂等重做；正文变化需重新分块并生成对应真实向量。模型profile改变时使用新的collection，不能混写。已知collection丢失或日志损坏需先明确恢复来源并执行有意的重建流程，目前没有一键灾难恢复命令。

完整真实验收脚本在[证据目录](../researchflow/evidence/stage-6.5-live-2026-11-27/live_probe.py)，依赖本机上述专用数据。before阶段会写原验收库，并对专用live-*夹具执行更新/删除和确认丢失故障注入；stopped阶段要求仅停止本轮Qdrant；after阶段核对重启/重建后的56条数据。它不是默认离线测试，也不应对个人生产语料盲跑。

## 本轮真实结果与边界

- 1份真实论文的56条1024维正文向量成功写入；查询向量未当作文档入库。重复写入仍56条。Top-5命中的页码为2、1、5、10、2，分数和ID见原始记录；没有人工相关性标签，不能由这些分数计算或宣称Recall/MRR提升。
- 页码与文档过滤通过，错误版本/文档不返回命中；两个独立库的collection及chunk范围隔离通过。
- 仅在独立夹具库变更max_chunks策略上限，正文逐块完全一致，复用对应已有真实向量；旧56个点ID全部清除，新点56条。删除及重复删除后0条。未伪造内容变化后的Embedding或第二份真实论文。
- 受控故障：第一批32条实际落库后，客户端模拟丢失写入确认；得到index_timeout，日志保持pending、查询拒绝。重新完整同步后恢复56条。
- 实际停止数据库时得到index_unavailable。保留命名卷并重建容器，新客户端仍读到56条，Top-5 ID相同，分数在1e-6内一致；固定镜像digest后的再次重建也通过。不把容器重建扩大为整机断电验证。
- 新增36项离线测试通过（1.55s），完整ResearchFlow回归722 passed in 55.58s；3个Python文件Ruff lint/format通过，Compose解析通过。首轮测试因工作目录错误未收集，纠正后以完整结果为准；真实故障脚本重复运行时曾被旧夹具数据干扰，加入仅重置自身夹具的逻辑后重跑通过。
- 原有上游阻塞I/O的3项失败、已中止的全量核心套件及websockets依赖冲突本轮没有修复或重跑；722项不能代表全部上游CI。A03–A06人工评阅继续后置。

[运行、测试及最终源码绑定](../researchflow/evidence/stage-6.5-live-2026-11-27/validation.json)、[重建前记录](../researchflow/evidence/stage-6.5-live-2026-11-27/live-before.json)、[重建后记录](../researchflow/evidence/stage-6.5-live-2026-11-27/live-after.json)、[部署与D盘证据](../researchflow/evidence/stage-6.5-live-2026-11-27/runtime.json)。仓库不保存论文全文、向量数组或数据库文件。

目前只验证1份PDF和1条真实查询的数据库链路；10份语料、人工检索标签、回答质量、Dense/混合/重排评测、Agentic RAG及真实专业多Agent均未完成。下一步只做6.6检索证据工具与基于证据回答。

理解检查：为什么数据库返回HTTP 200，还需要检查completed、点ID集合和当前文档版本？
