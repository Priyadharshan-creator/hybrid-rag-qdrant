from app.chunker import chunk_page

TEXT = "# Title\n\n## A\n" + " ".join(f"alpha{i}" for i in range(400)) + "\n\n## B\nShort section about beta."


def test_chunks_respect_size_and_metadata():
    cs = chunk_page(TEXT, "doc", page=3, max_words=100, overlap=10)
    assert len(cs) >= 4
    assert all(len(c["text"].split()) <= 115 for c in cs)
    assert all(c["page"] == 3 and c["doc_id"] == "doc" for c in cs)
    assert any(c["section"] == "B" for c in cs)


def test_ids_are_stable_so_reingest_is_idempotent():
    a = chunk_page(TEXT, "doc", 1, max_words=100, overlap=10)
    b = chunk_page(TEXT, "doc", 1, max_words=100, overlap=10)
    assert [c["id"] for c in a] == [c["id"] for c in b]
    assert len({c["id"] for c in a}) == len(a)


def test_no_empty_chunks():
    assert all(c["text"].strip() for c in chunk_page(TEXT, "doc", 1, 100, 10))
