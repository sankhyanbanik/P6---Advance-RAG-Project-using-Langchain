from app.chains.rag_chain import RAGChain
from app.chains.rag_langchain import LangChainRAG

query = "What is AI?"

custom_rag = RAGChain()
langchain_rag = LangChainRAG()

print("CUSTOM RAG:")
print(custom_rag.run(query)["answer"])

print("\nLANGCHAIN RAG:")
print(langchain_rag.run(query)["answer"])