from app.retrieval.retriever import retrieve_documents
from app.retrieval.reranker import Reranker

docs = retrieve_documents("What is AI?")

reranker = Reranker()
reranked_docs = reranker.rerank("What is AI?", docs)

for doc in reranked_docs:
    print(doc.page_content[:100])
    print("------")