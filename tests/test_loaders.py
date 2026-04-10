from app.ingestion.loaders import load_documents

docs = load_documents("data/raw")
print(docs[0].page_content[:200])
print(docs[0].metadata)