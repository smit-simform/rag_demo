"""Fixed-size character chunking with overlap."""


def chunk_text(
    text: str, size: int | None = None, overlap: int | None = None
) -> list[str]:
    from app import config
    size = size if size is not None else config.CHUNK_SIZE
    overlap = overlap if overlap is not None else config.CHUNK_OVERLAP
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    if not text:
        return []
    chunks: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + size, n)
        chunks.append(text[start:end])
        if end == n:
            break
        start = end - overlap
    return chunks
