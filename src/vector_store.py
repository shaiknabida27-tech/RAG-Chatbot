import faiss
import numpy as np


def create_vector_store(embeddings):

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    embeddings = np.array(embeddings, dtype="float32")

    index.add(embeddings)

    return index


def search_vectors(index, query_embedding, k=2):

    query_embedding = np.array(
        [query_embedding],
        dtype="float32"
    )

    scores, indices = index.search(query_embedding, k)

    return scores, indices