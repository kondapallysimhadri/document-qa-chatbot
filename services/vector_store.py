from langchain_chroma import Chroma
from services.embeddings import get_embedding_model


def get_vector_store():

    embeddings = get_embedding_model()

    vector_db = Chroma(
        collection_name="document_qa",
        embedding_function=embeddings,
        persist_directory="./chroma_db",
    )

    return vector_db


def store_documents(chunks, document_id):

    vector_db = get_vector_store()

    # Check whether this document already exists
    existing = vector_db.get(where={"document_id": document_id}, limit=1)

    if existing["ids"]:
        return vector_db, False

    # Assign metadata
    for chunk in chunks:
        chunk.metadata["document_id"] = document_id

    # Generate unique chunk IDs
    ids = [f"{document_id}_{index}" for index in range(len(chunks))]

    # Store documents and embeddings
    vector_db.add_documents(documents=chunks, ids=ids)

    return vector_db, True
