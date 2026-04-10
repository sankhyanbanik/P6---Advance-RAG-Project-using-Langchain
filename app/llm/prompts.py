# app/llm/prompts.py

from langchain_core.prompts import ChatPromptTemplate


def get_rag_prompt():
    """
    Prompt template for RAG system
    """

    template = """
You are an AI assistant. Answer the question using ONLY the provided context.

Context:
{context}

Question:
{question}

Instructions:
- Use only the given context
- If the answer is not in the context, say "I don't know"
- Be clear and concise
- Do not hallucinate

Answer:
"""

    return ChatPromptTemplate.from_template(template)