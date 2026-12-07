from src.retriever import retrieve_documents

question = input("Ask a question about your document: ")

results = retrieve_documents(question, k=3)

print("\nRetrieved Documents:\n")

for i, result in enumerate(results, start=1):

    print(f"Result {i}")
    print("Source:", result["source"])
    print("Similarity score:", result["score"])
    print("Content:", result["text"])
    print("-" * 50)