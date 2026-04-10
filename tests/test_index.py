from langchain_core.documents import Document
from app.vectorstore.index_manager import add_documents

docs = [
    Document(page_content="AI is transforming the world."),
    Document(page_content="LangChain helps build RAG systems.")
]

add_documents(docs)