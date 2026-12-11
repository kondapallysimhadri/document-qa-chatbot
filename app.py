import hashlib
import os
import time
import traceback

import streamlit as st
from dotenv import load_dotenv
from loaders.document_loader import load_document
from services.chunking import split_documents
from services.rag import answer_question
from services.vector_store import store_documents

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(page_title="AI Document Q&A", page_icon="📚", layout="wide")


# --------------------------------------------------
# 2. ENVIRONMENT CONFIGURATION
# --------------------------------------------------

load_dotenv()

try:
    api_key = st.secrets.get("GROQ_API_KEY")
except Exception:
    api_key = None

api_key = api_key or os.getenv("GROQ_API_KEY")

if not api_key:
    st.error("Please configure your Groq API key.")
    st.stop()

os.environ["GROQ_API_KEY"] = api_key


# --------------------------------------------------
# 3. APPLICATION HEADER
# --------------------------------------------------

st.title("📚 AI Document Q&A Chatbot")

st.write("Upload documents and ask questions " "using Retrieval-Augmented Generation.")


# --------------------------------------------------
# 4. DOCUMENT UPLOAD
# --------------------------------------------------

uploaded_files = st.file_uploader(
    "Upload documents",
    type=["pdf", "txt", "docx", "csv", "md"],
    accept_multiple_files=True,
)


# --------------------------------------------------
# 5. DOCUMENT PROCESSING
# --------------------------------------------------

if st.button("Process Documents", type="primary"):

    if not uploaded_files:

        st.warning("Please upload documents first.")

    else:

        total_start = time.perf_counter()

        for file in uploaded_files:

            try:

                st.divider()

                with st.status(f"Processing {file.name}...", expanded=True) as status:

                    # STEP 1: Document ID

                    step_start = time.perf_counter()

                    document_id = hashlib.sha256(file.getvalue()).hexdigest()

                    st.write("1️⃣ Document ID generated")

                    st.write(f"Time: {time.perf_counter() - step_start:.2f}s")

                    # STEP 2: Load document

                    step_start = time.perf_counter()

                    st.write("2️⃣ Loading document...")

                    documents = load_document(file)

                    load_time = time.perf_counter() - step_start

                    st.write(f"Document loading completed: {load_time:.2f}s")

                    st.write(f"Document sections: {len(documents)}")

                    # STEP 3: Chunking

                    step_start = time.perf_counter()

                    st.write("3️⃣ Splitting into chunks...")

                    chunks = split_documents(documents)

                    chunk_time = time.perf_counter() - step_start

                    if not chunks:

                        status.update(label="No text found", state="error")

                        st.warning(f"No text extracted from {file.name}")

                        continue

                    st.write(f"Chunking completed: {chunk_time:.2f}s")

                    st.write(f"Total chunks generated: {len(chunks)}")

                    # STEP 4: Embeddings and ChromaDB

                    step_start = time.perf_counter()

                    st.write("4️⃣ Generating embeddings and storing in ChromaDB...")

                    vector_db, inserted = store_documents(chunks, document_id)

                    storage_time = time.perf_counter() - step_start

                    st.write(f"Embedding + storage time: {storage_time:.2f}s")

                    total_file_time = load_time + chunk_time + storage_time

                    st.write(f"Total file processing time: {total_file_time:.2f}s")

                    status.update(label=f"Completed: {file.name}", state="complete")

                if inserted:

                    st.success(
                        f"✅ {file.name}: "
                        f"{len(chunks)} chunks indexed successfully."
                    )

                else:

                    st.info(f"ℹ️ {file.name}: Already indexed.")

            except Exception as e:

                st.error(f"Error processing {file.name}: {str(e)}")

                st.subheader("Complete Error Traceback")

                st.code(traceback.format_exc(), language="text")

        total_time = time.perf_counter() - total_start

        st.divider()

        st.success(f"Document processing finished in {total_time:.2f} seconds.")


# --------------------------------------------------
# 6. QUESTION ANSWERING
# --------------------------------------------------

st.divider()

st.subheader("💬 Ask Your Documents")

question = st.text_input(
    "Enter your question", placeholder="Example: What are my technical skills?"
)


if st.button("Get Answer"):

    if not question.strip():

        st.warning("Please enter a question.")

    else:

        try:

            with st.spinner("Retrieving relevant information and generating answer..."):

                answer, sources = answer_question(question)

            st.subheader("🤖 AI Answer")

            st.write(answer)

            st.subheader("📄 Retrieved Sources")

            if sources:

                for source in sources:

                    filename = source.metadata.get("source", "Unknown")

                    page = source.metadata.get("page")

                    location = f" | Page {page + 1}" if isinstance(page, int) else ""

                    st.write(f"📄 {filename}{location}")

                    st.caption(source.page_content[:300])

            else:

                st.info("No source documents were retrieved.")

        except Exception as e:

            st.error(f"Question answering failed: {str(e)}")

            st.subheader("Complete Error Traceback")

            st.code(traceback.format_exc(), language="text")
