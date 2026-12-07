from src.document_loader import extract_text

file_path = "documents/sample.pdf"

try:
    text = extract_text(file_path)

    print("\n--- EXTRACTED DOCUMENT TEXT ---\n")
    print(text)

    print("\n--- DOCUMENT STATISTICS ---")
    print("Total characters:", len(text))

except Exception as e:
    print("Error:", e)