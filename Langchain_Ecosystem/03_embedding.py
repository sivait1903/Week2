# Embeddings - convert to a list of numbers call a vector

## using hugging face fee or ocal model (free)
'''
from langchain_huggingface import HuggingFaceEmbeddings
import gc

# 1. Initialize the lightweight embedding model
# A small, free, popular embedding model
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
print("Embedding model is ready!")

# 2. Test embedding a single sentence
sample_text = "RAG helps AI models answer questions using external documents."
vector = embeddings.embed_query(sample_text)

# 3. Display the output details
print(f"Original Text: '{sample_text}'")
print(f"How many numbers in this vector?: {len(vector)}")
print(f"First 2 numbers in vector: {vector[:2]}\n")

# 4. Clean up memory
del embeddings
gc.collect()
print("Memory cleaned up successfully.")
'''

# Embeddings - convert to a list of numbers call a vector
## using openAI model  (paid) - need openApi 

from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
import os
import gc

load_dotenv()

myapi_key = os.getenv("openai_api_key")

# 1. Initialize the OpenAI embedding model
openai_embeddings = OpenAIEmbeddings(model="text-embedding-3-small", api_key = myapi_key)
print("OpenAI embedding model is ready!")

# 2. Test embedding a single sentence
text = "This AI training course is designed to improve my AI skills and knowledge.Additionally, it will help me understand how to use AI tools effectively in real-world applications."
vector = openai_embeddings.embed_query(text)

# 3. Display the output details
print(f"Original Text: '{text}'")
print(f"How many numbers in this vector?: {len(vector)}")
print(f"First 3 numbers in vector: {vector[:3]}\n")

# 4. Clean up memory
del openai_embeddings
gc.collect()
print("Memory cleaned up successfully.")