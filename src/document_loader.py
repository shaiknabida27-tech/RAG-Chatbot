from pypdf import PdfReader
import os

def extract_text(file_path):

    if not os.path.exists(file_path):
        raise FileNotFoundError("Document not found!")
    if file_path.endswith(".txt"):
        with open(file_path,"r",encoding="utf-8") as file:
            text=file.read()
    elif file_path.endswith(".pdf"):
        reader=PdfReader(file_path)
        text=""

        for page in reader.pages:
            text+=page.extract_text() or ""
    else:
        raise ValueError("Unsupported file format!")

    return text

