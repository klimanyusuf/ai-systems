def chunk_text(text: str, size: int = 120, overlap: int = 20) -> list[str]:
    """Word-window chunks with overlap, so an answer spanning a boundary is still retrievable."""
    if size <= overlap or size < 1:
        raise ValueError("size must be greater than overlap")
    words = text.split()
    if not words:
        return []
    step = size - overlap
    chunks: list[str] = []
    i = 0
    while True:
        chunks.append(" ".join(words[i : i + size]))
        if i + size >= len(words):
            break
        i += step
    return chunks
