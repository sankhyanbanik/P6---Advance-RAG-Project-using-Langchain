from app.llm.prompts import get_rag_prompt

prompt = get_rag_prompt()

formatted = prompt.format(
    context="AI is the simulation of human intelligence.",
    question="What is AI?"
)

print(formatted)