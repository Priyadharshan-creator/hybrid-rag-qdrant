"""Structure-aware chunking: split on headings and paragraphs, pack to a word budget,
carry a small overlap between chunks of the same section."""
import hashlib
import re
import uuid

_heading = re.compile(r"^(#{1,6})\s+(.*)$")


def _blocks(text: str):
    """Yield (section, paragraph) pairs, tracking the latest heading."""
    section = ""
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        lines = para.splitlines()
        m = _heading.match(lines[0])
        if m:
            section = m.group(2).strip()
            para = "\n".join(lines[1:]).strip()
            if not para:
                continue
        yield section, para


def chunk_page(text, doc_id, page=1, title="", max_words=180, overlap=30):
    chunks, buf, total, fresh = [], [], 0, 0   # fresh = words that are not overlap text
    cur_section = ""

    def flush(carry_overlap=True):
        nonlocal buf, total, fresh
        if fresh > 0:
            body = "\n\n".join(buf)
            h = hashlib.sha256(f"{doc_id}|{page}|{body}".encode()).hexdigest()
            chunks.append({
                "id": str(uuid.UUID(h[:32])),  # stable ID: re-ingesting never duplicates
                "text": body, "doc_id": doc_id, "page": page,
                "section": cur_section, "title": title or doc_id,
            })
            tail = body.split()[-overlap:] if (overlap and carry_overlap) else []
            buf, total = ([" ".join(tail)] if tail else []), len(tail)
        else:
            buf, total = [], 0
        fresh = 0

    def add(words):
        nonlocal total, fresh
        if total + len(words) > max_words and fresh > 0:
            flush()
        buf.append(" ".join(words))
        total += len(words)
        fresh += len(words)

    step = max(1, max_words - overlap)
    for section, para in _blocks(text):
        if section != cur_section:
            flush(carry_overlap=False)       # never carry text across sections
            cur_section = section
        words = para.split()
        while len(words) > max_words:
            add(words[:step])
            words = words[step:]
        if words:
            add(words)
    flush(carry_overlap=False)
    return chunks
