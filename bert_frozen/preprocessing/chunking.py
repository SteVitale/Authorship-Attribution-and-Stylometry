"""Cut a document (list of token ids) into chunks."""


def chunk_ids(ids: list, chunk_size: int, overlap: int = 0) -> list:
    """Return a list of chunks, each with at most chunk_size token ids.

    A short tail (less than half a chunk) is dropped,
    unless the document has no other chunk.
    """
    step = chunk_size - overlap
    chunks = []
    for start in range(0, len(ids), step):
        piece = ids[start:start + chunk_size]
        if len(piece) < chunk_size // 2 and chunks:
            break
        chunks.append(piece)
        if start + chunk_size >= len(ids):  # reached the end
            break
    return chunks
