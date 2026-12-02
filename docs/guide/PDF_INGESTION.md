# 6.2 本地PDF按页解析

本模块只完成本地输入到物理页正文的解析，不负责复制入库、分块、Embedding、持久化索引或注册生产工具。使用已有后端环境，无新增依赖；pdfplumber仍是锁文件中的传递依赖，未来打包时需单独确认直接依赖声明。

## 原理与源码路线

上游backend/packages/harness/deerflow/utils/file_conversion.py中的_convert_with_markitdown返回整本text_content，不提供逐页证据契约。本模块保留上游行为，独立实现：

1. researchflow/retrieval/contracts.py：PdfLimits、PdfPage、PdfResult。原文不清洗、不strip，物理页号1起始，空白页保留；无文本单独标记no_text，不能据此断言扫描件。
2. researchflow/retrieval/pdf.py：PdfImporter.parse校验库内相对路径、后缀/文件头/大小，读取有界字节快照。相同library_id与规范化相对路径形成document_id，原始字节SHA-256形成document_revision；改内容保留文档ID、更新版本，改名被视为另一文档。source_url只作来源记录，不发网络请求。
3. researchflow/retrieval/worker.py：在独立Python进程中，基于实际安装的pdfminer.PDFPage.create_pages逐页构造pdfplumber.Page并关闭页缓存，不使用不存在的PDF.iter_pages。提取文本保留原状，页数与字符数溢出时整次失败，不返回部分正文冒充成功。
4. 父进程对communicate设置超时；超时kill/wait并返回parse_timeout，取消同样回收子进程并传播CancelledError。不是只对线程等待设置超时。

默认限制：20MiB、200页、单页100000字符、整本文本2000000字符、解析进程30秒。它们是工程初值，不是性能实验结果，也不是操作系统内存硬限额；计时不含排队和文件快照读取。每个PdfImporter实例串行；调用方应按文献库复用单实例，多个实例/进程尚无全局限流。

## 本地使用

从<REPOSITORY_ROOT>作为工作目录，用backend/.venv/Scripts/python.exe运行包含以下代码的脚本；命令行脚本调用asyncio.run时放在主入口保护中。

```python
import asyncio
from pathlib import Path
from researchflow.retrieval.pdf import PdfImporter

async def main():
    importer = PdfImporter(Path("<LOCAL_DATA_ROOT>/6.2-validation"), "arxiv-validation")
    result = await importer.parse("1706.03762v7.pdf", "https://arxiv.org/abs/1706.03762v7")
    print(result.status, len(result.pages), result.document_revision)

if __name__ == "__main__":
    asyncio.run(main())
```

失败使用稳定error_code，不输出底层异常内容。缺失/越界路径、类型/头不符、损坏/加密、字节/页数/正文超限、超时和进程启动失败均不作为成功空结果。配置和元数据不合法直接由Pydantic拒绝，库根目录缺失由初始化报错。真实加密夹具以已知密码验证可打开，再验证默认拒绝；另有注入异常和symlink检测的单元测试，不能把注入当真实攻击实验。

## 已验证与边界

公开输入来自https://arxiv.org/pdf/1706.03762v7，原文件2,215,244字节，保存在<LOCAL_DATA_ROOT>/6.2-validation/1706.03762v7.pdf，未复制到仓库。真实结果为15个物理页，来源/文件哈希/每页字符数见docs/researchflow/evidence/stage-6.2-pdf-2026-11-27/real-pdf.json。此记录不含论文全文，不代表已完成10份语料入库或人工语义核验。

解析器不执行PDF中的文字指令。尚未验证多栏阅读顺序、复杂公式/表格和OCR；文本提取成功不等于布局还原正确。路径防护面向可信本地专用目录，拒绝已检测到的symlink/junction与逃逸，不提供对恶意并发替换文件系统的原子隔离保证；不要把不可信用户可写目录直接暴露为服务。此子进程是可终止执行边界，不是安全沙箱或系统内存隔离。

```powershell
& backend/.venv/Scripts/python.exe -B -m pytest researchflow/tests/test_pdf.py -q -p no:cacheprovider
& backend/.venv/Scripts/python.exe -B -m pytest researchflow/tests -q -p no:cacheprovider
& backend/.venv/Scripts/python.exe -B -m ruff check --no-cache researchflow/retrieval researchflow/tests/test_pdf.py
& backend/.venv/Scripts/python.exe -B -m ruff format --check --no-cache researchflow/retrieval researchflow/tests/test_pdf.py
```

下一子任务仅6.3清洗、分块及版本生命周期；本轮不安装向量库或Embedding模型。新增安装、缓存与数据沿用D盘优先偏好。

理解检查：同一路径的PDF内容改变时，为什么document_id可以不变，但document_revision必须改变？为什么无文本应作为独立状态，而不是自动判为扫描件？
