from src.embedder import generate_embeddings

chunks = [
    "Java is a programming language.",
    "Python is used for artificial intelligence.",
    "Java supports object oriented programming."
]

embeddings = generate_embeddings(chunks)

print("Total embeddings:", len(embeddings))
print("Embedding dimensions:", embeddings.shape)
print("First embedding:")
print(embeddings[0])