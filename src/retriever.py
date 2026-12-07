import faiss
import json
import numpy as np

from src.embedder import generate_embeddings


def load_vector_store():

    index = faiss.read_index("faiss.index")

    with open("chunks.json", "r", encoding="utf-8") as file:
        data = json.load(file)

    return index, data


def retrieve_documents(question, k=3):

    # Load FAISS index and document chunks
    index, data = load_vector_store()

    chunks = data["chunks"]
    metadata = data["metadata"]

    # Generate question embedding
    query_embedding = generate_embeddings([question])

    query_embedding = np.asarray(
        query_embedding,
        dtype="float32"
    )

    # Search FAISS
    scores, indices = index.search(query_embedding, min(k, index.ntotal))

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        results.append({
            "text": chunks[idx],
            "source": metadata[idx]["source"],
            "score": float(score)
        })

    return results