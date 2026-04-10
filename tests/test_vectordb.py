from app.vectorstore.vectordb import get_vectorstore

db = get_vectorstore()
print("Vector DB loaded:", db)