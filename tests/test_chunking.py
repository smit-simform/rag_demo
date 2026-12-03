"""Chunking unit tests — TDD: written first, must fail before chunking.py exists."""

from app.services.chunking import chunk_text
from tests.constants import TEST_CHUNK_OVERLAP, TEST_CHUNK_SIZE


def test_basic_chunking_splits_long_text():
    text = "a" * 2500
    chunks = chunk_text(text, size=TEST_CHUNK_SIZE, overlap=TEST_CHUNK_OVERLAP)
    assert len(chunks) == 3
    assert all(len(c) <= TEST_CHUNK_SIZE for c in chunks)


def test_overlap_preserved():
    text = "0123456789" * 200  # 2000 chars
    chunks = chunk_text(text, size=TEST_CHUNK_SIZE, overlap=TEST_CHUNK_OVERLAP)
    # tail of chunk0 should equal head of chunk1 (overlap region)
    assert chunks[0][-TEST_CHUNK_OVERLAP:] == chunks[1][:TEST_CHUNK_OVERLAP]


def test_short_text_single_chunk():
    assert chunk_text("hello", size=TEST_CHUNK_SIZE, overlap=TEST_CHUNK_OVERLAP) == [
        "hello"
    ]


def test_empty_text_no_chunks():
    assert chunk_text("", size=TEST_CHUNK_SIZE, overlap=TEST_CHUNK_OVERLAP) == []


def test_overlap_must_be_smaller_than_size():
    try:
        chunk_text("abc", size=100, overlap=100)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError when overlap >= size")
