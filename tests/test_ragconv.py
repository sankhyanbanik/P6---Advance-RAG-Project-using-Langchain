from app.chains.conversational_chain import ConversationalRAG

chat = ConversationalRAG()

res1 = chat.run("What is AI?")
print(res1["answer"])

res2 = chat.run("Explain more")
print(res2["answer"])