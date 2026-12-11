# AI Document Q&A Chatbot

An AI-powered Document Question Answering system that allows users to upload documents and ask questions in natural language. It uses **Retrieval-Augmented Generation (RAG)** to retrieve relevant information from uploaded documents and generate context-aware answers using an LLM.

## 🚀 Features

- Upload documents in PDF, TXT, DOCX, CSV, and Markdown formats.
- Extract and process document content using LangChain loaders.
- Split documents into manageable chunks using `RecursiveCharacterTextSplitter`.
- Generate semantic embeddings using HuggingFace Sentence Transformers.
- Store and retrieve document vectors using ChromaDB.
- Perform similarity-based document retrieval.
- Generate answers using the Groq LLM API.
- Interact with uploaded documents through a Streamlit interface.
- Use retrieved document context to generate grounded answers.

## 🏗️ Architecture

```text
                 User
                  |
                  v
           Streamlit UI
                  |
                  v
          Document Upload
                  |
                  v
          Document Loaders
                  |
                  v
          Text Chunking
                  |
                  v
       HuggingFace Embeddings
                  |
                  v
              ChromaDB
           (Vector Storage)
                  |
                  v
           User Question
                  |
                  v
          Similarity Search
                  |
                  v
        Retrieve Relevant Chunks
                  |
                  v
            Groq LLM
                  |
                  v
          Generated Answer
```

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| LangChain | RAG pipeline and document processing |
| HuggingFace | Text embedding generation |
| Sentence Transformers | Semantic embeddings |
| ChromaDB | Vector database |
| Groq API | LLM inference |
| Streamlit | Interactive web interface |

## 📁 Project Structure

```text
document-qa-chatbot/
│
├── app.py
├── requirements.txt
├── .env
├── .gitignore
│
├── loaders/
│   ├── __init__.py
│   └── document_loader.py
│
├── services/
│   ├── __init__.py
│   ├── chunking.py
│   ├── embeddings.py
│   ├── vector_store.py
│   └── rag.py
│
└── chroma_db/
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/sure-trust/SIMHADRI-K-g7-gen-ai.git
cd SIMHADRI-K-g7-gen-ai/Assignments/document-qa-chatbot
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
```

Activate it:

**macOS / Linux**
```bash
source .venv/bin/activate
```

**Windows**
```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-20b
```

Replace the API key placeholder with your own Groq API key. Never upload `.env` or expose your API key on GitHub.

### 5. Run the application

```bash
python -m streamlit run app.py
```

The application will open in your browser.

## 🔍 How It Works

1. **Document Upload:** The user uploads a supported document.
2. **Document Loading:** LangChain extracts the document content.
3. **Text Chunking:** The content is divided into smaller text chunks.
4. **Embedding Generation:** HuggingFace converts chunks into numerical vectors.
5. **Vector Storage:** ChromaDB stores the vectors for semantic retrieval.
6. **Question Processing:** The user's question is converted into an embedding and used to retrieve relevant chunks.
7. **LLM Generation:** Groq generates an answer using the retrieved context.
8. **Response:** The application displays the generated answer to the user.

## 🧠 RAG Implementation

This project follows the Retrieval-Augmented Generation approach:

- **Retrieval:** Finds relevant document chunks using semantic similarity.
- **Augmentation:** Adds retrieved content to the LLM prompt.
- **Generation:** Produces an answer grounded in the retrieved document context.

The system is designed to avoid unsupported answers by instructing the LLM to use retrieved document context.

## 🔐 Environment Variables

| Variable | Description |
|---|---|
| `GROQ_API_KEY` | API key for Groq |
| `GROQ_MODEL` | LLM model identifier |

## 🎯 Project Objective

The objective is to build a practical document intelligence application that combines document processing, semantic search, vector databases, and Large Language Models to make information retrieval from documents easier and more interactive.

## 👨‍💻 Author

**Simhadri Kondapally**

AI Engineer | Generative AI | LLMs | RAG | AI Agents | Python

GitHub: [kondapallysimhadri](https://github.com/kondapallysimhadri)

---

*Built as a hands-on Generative AI project to explore Retrieval-Augmented Generation and LLM-powered applications.*
