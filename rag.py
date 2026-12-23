import requests
import numpy as np
from pathlib import Path

OLLAMA = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "qwen3:4b-instruct"

def embed(texts):
    r = requests.post(f"{OLLAMA}/api/embed", json={"model": EMBED_MODEL, "input": texts})
    return np.array(r.json()["embeddings"])

def ask_llm(prompt): 
    r = requests.post(f"{OLLAMA}/api/chat", json={
        "model": CHAT_MODEL, "stream": False,
        "messages": [{"role": "user", "content": prompt}],
    })
    return r.json()["message"]["content"]

# print(ask_llm("What is the capital of India?")) #The capital of India is New Delhi.
# print(embed("What is the capital of India?")) # list of numerical values

chunks = []
for file in Path("docs").glob("*.md"):
    chunks += [p.strip() for p in file.read_text(encoding="utf-8").split("\n\n") if p.strip()]
    
chunk_vectors = embed(chunks)
print((f"Indexed {len(chunks)} chunks\n"))  

# for i, chunk in enumerate(chunks):
#     if "What is the café's opening time?" in chunk:
#         print("Found at index:", i)

#         print("\nPrevious chunk:")
#         print(chunks[i-1] if i > 0 else "None")

#         print("\nMatched chunk:")
#         print(chunk)

#         print("\nNext chunk:")
#         print(chunks[i+1] if i+1 < len(chunks) else "None")
# def retrieve(question, k=3):
#     q = embed([question])[0]
#     scores = chunk_vectors @ q / (np.linalg.norm(chunk_vectors, axis=1) * np.linalg.norm(q))
#     return [chunks[i] for i in np.argsort(scores)[::-1][:k]]
def retrieve(question, k=3):
    q = embed([question])[0]

    scores = chunk_vectors @ q / (
        np.linalg.norm(chunk_vectors, axis=1) *
        np.linalg.norm(q)
    )

    top_indices = np.argsort(scores)[::-1][:k]

    for rank, i in enumerate(top_indices, start=1):
        print(f"\n--- Rank {rank} | Score: {scores[i]:.4f} ---")
        print(chunks[i])
        

    return [chunks[i] for i in top_indices]

while True:
    question = input("Ask: ")
    context = "\n\n".join(retrieve(question))
    # print(context)
    prompt = f"""Answer the question using ONLY the context below.
    If the answer isn't in the context, say "I don't know".
    Context:
    {context}
    
    Question: {question}"""
    print("==============ANSWER===============")
    print("\n" + ask_llm(prompt) + "\n")
    
