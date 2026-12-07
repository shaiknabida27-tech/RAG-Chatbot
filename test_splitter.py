
from src.text_splitter import split_text

text = """
Java is a programming language.
Java supports inheritance.
Java supports polymorphism.
Java uses JVM.
Python is also a programming language.
"""

chunks = split_text(text, chunk_size=10, overlap=3)

print("TOTAL CHUNKS:", len(chunks))

for i, chunk in enumerate(chunks):
    print(f"\n--- CHUNK {i+1} ---")
    print(chunk)
