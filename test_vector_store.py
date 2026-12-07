from src.embedder import generate_embeddings
from src.vector_store import create_vector_store, search_vectors

chunks = [
    "Java is a programming language.",
    "Python is used for artificial intelligence.",
    "Java supports object oriented programming."
]

# Generate embeddings
embeddings = generate_embeddings(chunks)

# Create vector database
index = create_vector_store(embeddings)

print("Vector database created!")
print("Total vectors:", index.ntotal)

# Search
query = "What is Java?"

query_embedding = generate_embeddings([query])[0]

scores, indices = search_vectors(index, query_embedding, k=2)

print("\nSearch Results:")

for i in indices[0]:
    print(chunks[i])