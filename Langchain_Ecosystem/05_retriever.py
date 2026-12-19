#Step 1: Build a vector store (same as before)


from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

texts = [
    "Python is a programming language used for AI.",
    "Streamlit is used to build web apps quickly.",
    "LangChain helps connect AI models with your data.",
    "Dogs are friendly and loyal animals."
]
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vector_store = FAISS.from_texts(texts, embeddings)
print("Vector store ready!")

#Step 2: Create a Retriever
retriever = vector_store.as_retriever(search_kwargs={"k": 1})  # return top 1 result
print("Retriever is ready!")

#Step 3: Ask a question and retrieve relevant information
question = "Was dog is a pet animal?"
results = retriever.invoke(question)
print("Question:", question)
print("\nRelevant information found:")
for r in results:
    print("-", r.page_content)

