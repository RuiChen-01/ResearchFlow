# 6.3 清洗、分块与本地版本清单

本轮在6.2的PdfResult上建立可追溯文本块，不修改上游转换器，不注册生产工具，无新增依赖、向量库或模型。原始PDF和包含全文的本地清单均保存在D盘专用数据目录，不进入Git。

## 源码与调用顺序

1. [pdf.py](../../researchflow/retrieval/pdf.py)的PdfImporter.parse返回原始页文本、来源、文档ID与内容SHA版本。
2. [chunking.py](../../researchflow/retrieval/chunking.py)的clean_page只规范空白；build_artifact生成CleanPage映射和页内Chunk；validate_mapping通过重新构建检查正文、ID与映射的一致性。
3. [library.py](../../researchflow/retrieval/library.py)的LocalLibrary.replace生成或更新文档清单，read读取原子快照，get_chunk只提供当前有效版本，delete写入删除标记并清空当前正文。数据是本地文件清单，不是向量数据库。

## 为什么清洗必须带映射

原页文本可能包含`A  B\r\nC`，清洗后变成`A B\nC`。两边的字符下标不再相同。SourceSpan保存clean_start/end与raw_start/end，全部采用左闭右开、Unicode字符下标；它不是UTF-8字节偏移，也不是PDF坐标框。

未变换的连续文本使用exact=True，可以按相同位移截取。规范化的空白区间使用exact=False，指向完整原始空白；若chunk边界落在变换后的空白内部，对应原始范围可比清洗片段稍宽，不能声称逐字一一对应。每个chunk同时保留text、raw_text、source_spans、文献库/文档/内容版本、来源URL、本地相对路径、物理页号和策略版本。完整原页文本另存在artifact.pdf.pages中。

首版只压缩空格/制表符，CRLF统一为换行，连续换行最多保留两个。不做Unicode兼容字符替换、断词拼接、页眉页脚删除或栏顺序重排，避免把推测当正文修复。section为空，不根据位置猜章节。

## 分块边界

默认800字符窗口、100字符重叠，严格页内，不跨页。空白页保留在clean_pages但不生成chunk。长段落按窗口截断，尚无语义切分。字符限制32–4000，重叠最多窗口一半，单文档最多10000块；解析输入上限仍限制200页/每页100000字符/总2000000字符。超限显式失败，不静默截断后入库。

chunk_id由库、文档、内容版本、解析器版本、完整分块配置、页号、清洗区间和正文共同计算，重复构建确定不变，内容或策略变化产生新ID。fingerprint另包含来源/路径等完整解析元数据，用于区分清单是否需要更新。此时没有Embedding，字符数量不代表Token数量；6.4须按实际模型Tokenizer检查并显式处理超长，不允许静默截断。

## 文件清单、更新与删除

LocalLibrary(root, library_id)把每份文档保存在root/library_id/document_id.json中。入口是同步本地组件；异步应用使用asyncio.to_thread调用，后续封装工具时复用。

- 相同fingerprint重复导入返回unchanged，不改清单字节、不增加generation。
- 内容、解析元数据或分块配置变化时，在OS咨询锁保护下写临时文件、flush/fsync，再os.replace原子替换。读取者看到旧版或新版完整清单；写入/替换失败保留原版。清单损坏会报错，不自动重置为空库。
- generation是本地变更序号，document_revision是PDF字节SHA，两者职责不同。expected_generation可实现先读后写的并发版本检查；过期写入返回LibraryConflict。锁竞争不无限等待，返回library_busy。锁依赖可信本地文件系统的正常语义，未验证网络盘或断电恢复。
- 当前清单只保留一份可读取artifact，变更历史记录created/updated/deleted/restored、前后版本和invalidated_chunk_ids。get_chunk同时校验库范围、当前内容版本与chunk ID；更新后旧块、删除后的块不再由该接口返回。
- delete写入删除标记并去掉当前正文，保留审计历史，不删除用户原始PDF；重复删除幂等。相同内容恢复后可重用确定性chunk ID，以当前清单为准。历史记录不是已部署向量索引的清理确认；6.5仍须实现向量更新、删除、失败重试及一致性校验。元数据变化时也可能需要更新同ID的索引payload。

该目录由调用方信任与管理，不直接暴露给不可信写入者。校验用于发现结构/映射不一致，不提供加密签名或防篡改认证。原子替换验证不等于所有文件系统、断电或硬件故障下的完整持久性保证。

## 实际验证

21项新增离线测试覆盖空白/中文/CRLF映射、原始片段、页内覆盖、确定性、限额、非法配置、映射篡改、幂等、清单重载、策略/内容更新、删除/恢复、库隔离、并发锁、过期generation、替换失败保留旧版与损坏清单。

完整ResearchFlow回归643 passed（66.66s），新增文件Ruff lint和format检查通过。命令从<REPOSITORY_ROOT>运行：

```powershell
& backend/.venv/Scripts/python.exe -B -m pytest researchflow/tests/test_chunking.py -q -p no:cacheprovider
& backend/.venv/Scripts/python.exe -B -m pytest researchflow/tests -q -p no:cacheprovider
& backend/.venv/Scripts/python.exe -B -m ruff check --no-cache researchflow/retrieval/chunking.py researchflow/retrieval/library.py researchflow/tests/test_chunking.py
& backend/.venv/Scripts/python.exe -B -m ruff format --check --no-cache researchflow/retrieval/chunking.py researchflow/retrieval/library.py researchflow/tests/test_chunking.py
```

真实输入沿用https://arxiv.org/abs/1706.03762v7，15物理页生成56块。清单写到<LOCAL_DATA_ROOT>/6.3-validation/arxiv-validation，重复导入字节不变，重新创建LocalLibrary后读取成功。10个样本执行程序偏移检查，人工映射/语义审核仍pending；不计作任务书要求的10个chunk人工抽检，也不是10份语料入库。实际证据仅存哈希、偏移和计数，见[real-chunks.json](../researchflow/evidence/stage-6.3-chunks-2026-11-27/real-chunks.json)。

本轮完成后停止；下一子任务6.4将单独确认Embedding模型、依赖和D盘缓存位置，再实现真实向量管道。

理解检查：分块参数变化但PDF文件未变，为什么仍要重建chunk并更新清单generation？为什么删除清单里的chunk还不能证明未来向量数据库也删除成功？
