from app.services.citation_service import extract_citations, format_citations
from langchain_core.documents import Document

docs = [
    Document(page_content="AI", metadata={"source": "ai.pdf", "page": 2}),
    Document(page_content="ML", metadata={"source": "ml.txt"})
]

citations = extract_citations(docs)
formatted = format_citations(citations)

print(formatted)