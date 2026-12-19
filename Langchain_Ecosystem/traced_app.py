

from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os
load_dotenv(override=True)
myapi_key = os.getenv("openai_api_key")
print("API key loaded:", bool(myapi_key))
my_langsmith_key = os.getenv("langsmith_api_key")
print("LangSmith key loaded:", bool(my_langsmith_key))

#os.environ["LANGSMITH_TRACING"] = "true"
#os.environ["LANGSMITH_PROJECT"] = "my2nd"     # any name you like

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

prompts = [
    "Say hello in one word.",
    "Explain what a Python decorator is in two sentences.",
    "Write a detailed, step-by-step explanation of how TCP's three-way handshake "
    "works, then compare it with QUIC's connection setup.",
]

for p in prompts:
    print(f"\nQ: {p}\nA: {llm.invoke(p).content}")