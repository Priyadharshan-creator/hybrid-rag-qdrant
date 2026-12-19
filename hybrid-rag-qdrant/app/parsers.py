import pathlib


def load_file(path: str):
    """Return a list of (page_number, text)."""
    p = pathlib.Path(path)
    ext = p.suffix.lower()
    if ext in (".md", ".txt"):
        return [(1, p.read_text(encoding="utf-8", errors="ignore"))]
    if ext == ".pdf":
        from pypdf import PdfReader  # pip install pypdf
        return [(i + 1, pg.extract_text() or "") for i, pg in enumerate(PdfReader(str(p)).pages)]
    if ext == ".docx":
        import docx  # pip install python-docx
        d = docx.Document(str(p))
        return [(1, "\n\n".join(par.text for par in d.paragraphs))]
    if ext in (".html", ".htm"):
        import re
        raw = p.read_text(encoding="utf-8", errors="ignore")
        raw = re.sub(r"<(script|style).*?</\1>", " ", raw, flags=re.S)
        return [(1, re.sub(r"<[^>]+>", " ", raw))]
    raise ValueError(f"unsupported file type: {ext}")
