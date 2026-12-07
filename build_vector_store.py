from pathlib import Path
import json
import numpy as np
import faiss

from src.document_loader import extract_text
from src.text_splitter import split_text
from src.embedder import generate_embeddings
from src.vector_store import create_vector_store


# STEP 1: Find documents

documents_folder = Path("documents")

files = list(documents_folder.glob("*.txt"))
files += list(documents_folder.glob("*.pdf"))

if not files:
    raise FileNotFoundError("No TXT or PDF documents found!")


all_chunks = []
all_metadata = []


# STEP 2: Read and split documents

for file_path in files:

    print(f"\nReading: {file_path.name}")

    text = extract_text(str(file_path))

    if not text.strip():
        print("Warning: Document contains no extractable text.")
        continue

    chunks = split_text(text, chunk_size=100, overlap=20)

    print("Chunks created:", len(chunks))

    for i, chunk in enumerate(chunks):

        all_chunks.append(chunk)

        all_metadata.append({
            "source": file_path.name,
            "chunk_id": i
        })


if not all_chunks:
    raise ValueError("No text chunks were generated!")


# STEP 3: Generate embeddings

embeddings = generate_embeddings(all_chunks)

embeddings = np.asarray(embeddings, dtype="float32")

print("\nEmbeddings shape:", embeddings.shape)


# STEP 4: Store embeddings in FAISS

index = create_vector_store(embeddings)

print("Vectors stored:", index.ntotal)


# STEP 5: Save FAISS index

faiss.write_index(index, "faiss.index")


# STEP 6: Save chunks and metadata

with open("chunks.json", "w", encoding="utf-8") as file:

    json.dump(
        {
            "chunks": all_chunks,
            "metadata": all_metadata
        },
        file,
        ensure_ascii=False,
        indent=4
    )


print("\nDocument ingestion completed successfully!")