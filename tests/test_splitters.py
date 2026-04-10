from app.ingestion.loaders import load_documents
from app.ingestion.splitters import split_documents

docs = load_documents("data/raw")
chunks = split_documents(docs)

print(len(chunks))
print(chunks[0].page_content)