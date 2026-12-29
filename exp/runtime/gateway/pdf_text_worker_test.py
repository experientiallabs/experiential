"""PDF reading limits apply across the complete request."""

import base64
import io

import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from exp.runtime.gateway import pdf_text_worker


def _pdf(*pages: str, encrypted: bool = False) -> str:
    """Make a base64 PDF with real compressed content streams and a standard font."""
    writer = PdfWriter()
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    for text in pages:
        page = writer.add_blank_page(width=612, height=792)
        if text:
            page[NameObject("/Resources")] = DictionaryObject(
                {
                    NameObject("/Font"): DictionaryObject({NameObject("/F1"): font}),
                }
            )
            stream = DecodedStreamObject()
            stream.set_data(f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode())
            page.replace_contents(stream.flate_encode())
    if encrypted:
        writer.encrypt("synthetic-password")
    out = io.BytesIO()
    writer.write(out)
    return base64.b64encode(out.getvalue()).decode()


def test_multiple_files_share_page_and_text_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    """Account for every document, page separator and UTF-8 byte without truncating."""
    files = [_pdf("One", "Two").encode(), _pdf("Three").encode()]
    monkeypatch.setattr(pdf_text_worker, "_MAX_PAGES", 3)
    monkeypatch.setattr(pdf_text_worker, "_MAX_TEXT_BYTES", 13)
    assert pdf_text_worker.extract_text(files) == ["One\n\nTwo", "Three"]
    monkeypatch.setattr(pdf_text_worker, "_MAX_PAGES", 2)
    with pytest.raises(ValueError, match="page limit"):
        pdf_text_worker.extract_text(files)
    monkeypatch.setattr(pdf_text_worker, "_MAX_PAGES", 3)
    monkeypatch.setattr(pdf_text_worker, "_MAX_TEXT_BYTES", 12)
    with pytest.raises(ValueError, match="text limit"):
        pdf_text_worker.extract_text(files)
