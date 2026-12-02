"""Disposable parser process: bounded snapshot on stdin, JSON result on stdout."""

import io
import json
import sys

import pdfplumber
from pdfminer.pdfdocument import PDFPasswordIncorrect
from pdfminer.pdfpage import PDFPage
from pdfplumber.page import Page
from pdfplumber.utils.exceptions import PdfminerException

from researchflow.retrieval.contracts import PdfLimits


def parse_snapshot(raw: bytes, limits: PdfLimits) -> dict:
    """Retain physical pages and reject overflow without returning partial evidence."""
    try:
        if len(raw) > limits.max_bytes:
            return {"error_code": "file_too_large"}
        with pdfplumber.open(io.BytesIO(raw)) as pdf:
            if pdf.doc.encryption:
                return {"error_code": "encrypted_pdf"}
            pages = []
            warnings = []
            total = 0
            # Iteration avoids constructing pdf.pages for all pages up front.
            for number, raw_page in enumerate(PDFPage.create_pages(pdf.doc), 1):
                if number > limits.max_pages:
                    return {"error_code": "page_limit"}
                page = Page(pdf, raw_page, page_number=number)
                try:
                    if number > limits.max_pages:
                        return {"error_code": "page_limit"}
                    text = (
                        page.extract_text(x_tolerance=1)
                        if limits.extraction_mode == "tight-spacing-v1"
                        else page.extract_text()
                    ) or ""
                    if "(cid:" in text:
                        warnings.append(
                            f"Physical page {number} contains unmapped PDF glyphs; consult the original page."
                        )
                    total += len(text)
                    if len(text) > limits.max_page_chars:
                        return {"error_code": "page_text_limit"}
                    if total > limits.max_total_chars:
                        return {"error_code": "document_text_limit"}
                    pages.append({"page_number": number, "text": text})
                finally:
                    page.close()
            if not pages:
                return {"error_code": "empty_pdf"}
            version = pdfplumber.__version__
            if limits.extraction_mode != "default":
                version += "+" + limits.extraction_mode
            return {"pages": pages, "parser_version": version, "warnings": warnings}
    except PDFPasswordIncorrect:
        return {"error_code": "encrypted_pdf"}
    except PdfminerException as exc:
        wrapped = exc.args[0] if exc.args else None
        return {
            "error_code": "encrypted_pdf"
            if isinstance(wrapped, PDFPasswordIncorrect)
            else "invalid_pdf"
        }
    except Exception:
        # No parser exception strings: they can contain document text or host paths.
        return {"error_code": "invalid_pdf"}


def main() -> None:
    """Read at most the configured byte cap plus one overflow sentinel."""
    limits = PdfLimits.model_validate_json(sys.argv[1])
    raw = sys.stdin.buffer.read(limits.max_bytes + 1)
    print(json.dumps(parse_snapshot(raw, limits), ensure_ascii=True))


if __name__ == "__main__":
    main()
