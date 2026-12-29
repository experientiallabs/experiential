"""Extract embedded text in a short-lived interpreter with no gateway state."""

from __future__ import annotations

import base64
import io
import json
import sys

if sys.platform == "linux":
    import resource

_MAX_PAGES = 100
_MAX_TEXT_BYTES = 512 * 1024
_MAX_MEMORY = 256 * 1024 * 1024


def extract_text(documents: list[bytes]) -> list[str]:
    """Read all pages in order, rejecting partial, encrypted or oversized results.

    Args:
        documents: One base64 string per inline user PDF.

    Returns:
        One string per document, with a blank line between pages.

    Raises:
        ValueError: A PDF cannot be represented within the shared text budget.
        PdfReadError: A file is malformed.
    """
    from pypdf import PdfReader

    pages_left = _MAX_PAGES
    bytes_left = _MAX_TEXT_BYTES
    results: list[str] = []
    for data in documents:
        reader = PdfReader(io.BytesIO(base64.b64decode(data, validate=True)), strict=True)
        if reader.is_encrypted or not 0 < len(reader.pages) <= pages_left:
            raise ValueError("unreadable document or page limit")
        pages_left -= len(reader.pages)
        pages: list[str] = []
        for page in reader.pages:
            text = page.extract_text().strip()
            bytes_left -= len(text.encode("utf-8")) + (2 if pages else 0)
            if not text or bytes_left < 0:
                raise ValueError("unreadable page or text limit")
            pages.append(text)
        results.append("\n\n".join(pages))
    return results


def main() -> int:
    """Read validated base64 lines from stdin and emit only complete JSON results."""
    if sys.platform != "linux":
        return 3
    # Limit address space before importing the parser or reading any caller data.
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    if soft == resource.RLIM_INFINITY or soft > _MAX_MEMORY:
        resource.setrlimit(resource.RLIMIT_AS, (_MAX_MEMORY, hard))
    # The isolated interpreter skips site initialization, including .pth files.
    sys.path.append(sys.argv[1])
    try:
        result = extract_text(sys.stdin.buffer.read().splitlines())
    except ImportError:
        return 3
    except Exception:  # noqa: BLE001 - parser diagnostics may contain document text.
        return 4
    sys.stdout.buffer.write(json.dumps(result, ensure_ascii=False).encode("utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
