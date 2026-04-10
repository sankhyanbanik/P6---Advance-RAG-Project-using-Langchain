from app.retrieval.retriever import retrieve_documents

docs = retrieve_documents("What is AI?")

for doc in docs:
    print(doc.page_content[:100])
    print(doc.metadata)
    print("------")