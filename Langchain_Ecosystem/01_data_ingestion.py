#create simple file to load
text = """Langchain is a framework for building AI apps.
It helps connect language models with your own data.
RAG means Retrieval-Augmented Generation."""

with open("sample.txt", "w") as f:
    f.write(text)   

print("Sample text file created: sample.txt")