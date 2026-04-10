from app.llm.llm_client import get_llm

llm = get_llm()

response = llm.invoke("What is AI?")
print(response.content)