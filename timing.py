import time
from rag import retriever, prompt, llm

q = "How many times does the consumer retry before the dead-letter topic?"

t = time.time()
hits = retriever.invoke(q)
print(f"retrieval (embedding the question): {time.time() - t:.1f}s")

context = "\n\n".join(f"[{i}] ({d.metadata['source']})\n{d.page_content}"
                      for i, d in enumerate(hits, 1))
msg = prompt.invoke({"context": context, "question": q})

t = time.time()
out = llm.invoke(msg)
print(f"chat model call: {time.time() - t:.1f}s")
print(out.text)