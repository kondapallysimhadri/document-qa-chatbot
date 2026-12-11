import os

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from services.vector_store import get_vector_store


def answer_question(question):

    # Step 1: Connect to vector database
    vector_db = get_vector_store()

    # Step 2: Create retriever
    retriever = vector_db.as_retriever(search_kwargs={"k": 5})

    # Step 3: Retrieve relevant chunks
    retrieved_docs = retriever.invoke(question)

    if not retrieved_docs:
        return "No relevant information found.", []

    # Step 4: Prepare context
    context = "\n\n".join(document.page_content for document in retrieved_docs)

    # Step 5: Initialize Groq LLM
    llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)
    print("DEBUG: Using Groq model:", "openai/gpt-oss-20b")

    # Step 6: Create RAG prompt
    messages = [
        SystemMessage(content="""
            You are an AI document assistant.

            Answer questions using only the
            retrieved document context.

            Do not invent information.

            If information is unavailable,
            say that it was not found
            in the uploaded documents.
            """),
        HumanMessage(content=f"""
            Document Context:

            {context}

            User Question:

            {question}

            Provide a clear answer.
            """),
    ]

    # Step 7: Generate answer
    response = llm.invoke(messages)

    # Step 8: Return answer and sources
    return response.content, retrieved_docs
