def chunk_text(text, max_length=500):
    words = text.split()
    chunks, current = [], []
    count = 0

    for word in words:
        current.append(word)
        count += 1
        if count >= max_length:
            chunks.append(" ".join(current))
            current, count = [], 0

    if current:
        chunks.append(" ".join(current))
    return chunks
