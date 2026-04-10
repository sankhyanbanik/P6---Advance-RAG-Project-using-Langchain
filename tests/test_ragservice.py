from app.services.rag_service import RAGService

service = RAGService()

# Single query
res = service.query("What is AI?")
print(res["answer"])

# Chat
res2 = service.chat("Explain more")
print(res2["answer"])