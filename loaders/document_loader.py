from pathlib import Path
from tempfile import NamedTemporaryFile

from langchain_community.document_loaders import (
    CSVLoader,
    Docx2txtLoader,
    PyPDFLoader,
    TextLoader,
)

SUPPORTED_TYPES = [".pdf", ".txt", ".docx", ".csv", ".md"]


def load_document(uploaded_file):

    extension = Path(uploaded_file.name).suffix.lower()

    if extension not in SUPPORTED_TYPES:
        raise ValueError("Unsupported document format")

    temp_path = None

    try:

        with NamedTemporaryFile(delete=False, suffix=extension) as temp_file:

            temp_file.write(uploaded_file.getvalue())
            temp_path = temp_file.name

        if extension == ".pdf":
            documents = PyPDFLoader(temp_path).load()

        elif extension in [".txt", ".md"]:
            documents = TextLoader(temp_path, encoding="utf-8").load()

        elif extension == ".docx":
            documents = Docx2txtLoader(temp_path).load()

        elif extension == ".csv":
            documents = CSVLoader(temp_path, encoding="utf-8").load()

        for document in documents:
            document.metadata["source"] = uploaded_file.name

        return documents

    finally:

        if temp_path:
            Path(temp_path).unlink(missing_ok=True)
