from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# 1. Load embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')

# 2. Sample documents
sentences = [
    "Java is a programming language.",
    "Java supports inheritance.",
    "Python is used for machine learning.",
    "Java supports polymorphism."
]

# 3. Generate embeddings
embeddings = model.encode(sentences)

# 4. Convert embeddings into float32
embeddings = np.array(embeddings).astype('float32')

# 5. Create FAISS index
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)

# 6. Store embeddings in FAISS
index.add(embeddings)

print("Total vectors stored:", index.ntotal)

# 7. Search query
query = "What is inheritance in Java?"

query_embedding = model.encode([query])
query_embedding = np.array(query_embedding).astype('float32')

# 8. Find similar vectors
distances, indices = index.search(query_embedding, k=2)

print("\nSearch Results:")

for i in indices[0]:
    print(sentences[i])