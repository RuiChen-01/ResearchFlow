# ResearchFlow 架构与维护

领域逻辑放在researchflow/，完整上游保留在backend/、frontend/等目录。依赖沿用后端uv锁文件，现阶段以源码导入方式接线，尚无独立安装发行包。

## 模块职责

| 模块 | 实际职责 |
| --- | --- |
| providers/base.py、arxiv.py、crossref.py | 统一异步Provider、Atom或JSON解析、源身份及错误 |
| reliability/ | 有界重试、Retry-After、单连接节流、内存TTL缓存 |
| research/ | 标识规范化、保守去重、引用/报告字段核对 |
| retrieval/pdf.py、worker.py、contracts.py | 本地字节快照、可终止解析进程、物理页与策略身份 |
| retrieval/chunking.py、library.py | 文本映射、chunk身份、manifest与版本变更 |
| retrieval/embedding.py、bge.py | 模型指纹、真实向量、受控worker生命周期 |
| retrieval/index.py、qdrant.py、sparse.py | 索引同步日志、当前版本校验、Dense与BM25集合 |
| retrieval/search_modes.py、reranker.py | RRF融合及可选重排，不把分数当正确率 |
| retrieval/evidence.py、server.py、model_view.py | 只读证据工具、当前版本回读和模型可见精简视图 |
| collaboration/contracts.py、control.py | 两专业角色输入/输出、工具范围、预算和Synthesis约束 |
| collaboration/sessions.py、extension.py | 完整运行身份路由、宿主接线与生命周期审计 |
| collaboration/presentation.py | 验收后确定性Markdown展示，原JSON和消息ID保留 |
| evaluation/、observability/ | 独立评测、记录、用量归属与保留未知值 |

上表路径相对于researchflow/，均为源码位置。不是每个模块有独立CLI；不要根据文件名猜命令。

## 数据与接线

入库流程：PdfImporter.parse → LocalLibrary.replace → EmbeddingPipeline.embed_chunks → VectorIndex.sync_document；需要混合检索时再对同一当前集合建立SparseSnapshot。向量和manifest伴随状态必须一起保留。模型/解析策略变化时重建或新建独立版本，不覆盖冻结基准后继续引用旧指标。

PDF的字节哈希用于document_revision，解析版本、分块参数、原文位置和内容参与chunk身份。可选tight-spacing-v1调整字符间距阈值；默认仍用原提取方式。未映射字体不猜测替换，公式/图表须原页复核。改变空格数量不等于准确率提高。

运行流程：原认证Gateway → researchflow-lead → 原生task委派文献及全文角色 → MCP与限定知识库 → 回传校验 → validate_synthesis当前证据回读 → presentation生成可读报告。模型原JSON与正式报告分别存储；页面完成状态不代表专家语义验收。

路由使用宿主user/thread/run/thread-incarnation完整身份。外部工具调用ID与native task ID不同，不可互换。全局可缓存的MCP拦截器在执行时查宿主task store，不在创建时捕获某一用户会话；该路由不是替代Gateway认证的新鉴权层。

上游插件middleware贡献会被观察性隔离，关键限制使用operator配置的HostMiddleware；插件仅传递生命周期服务。代码不硬编码业务到上游Agent核心。

## 取消与已知边界

原接口cancel?action=interrupt&wait=true等待本轮停止。只收到202不表示资源已释放；检查子任务终态、execution_cleanup_done、路由撤销及无成功报告。MCP会话缓存的释放和任务取消是两层，空闲服务进程可能保留到缓存退役。

恢复同一个run目前不自动复用既有研究输出目录；新run有独立身份。部分流式草稿可能显示结构化JSON，最终验收后才是Markdown。没有通用的一键语料初始化/干净环境部署保证。

Crossref每次结果携带日期/全文范围说明；当前缓存包装不缓存含warnings结果，因此不宣称Crossref缓存收益。Redis只是可选上游依赖，并未作为本扩展已完成的生产缓存；不宣称新增MySQL设计已实现。

## 维护原则

先读根AGENTS.md及对应上游目录规范；保持LICENSE和第三方署名。修改后只跑与改动相关的测试，源码/依赖发生实质变化时再决定是否全量。模型在线实验、质量评分、程序引用核验和离线夹具测试分别记录，缺失字段保持null，不用通过率掩盖未知项。
