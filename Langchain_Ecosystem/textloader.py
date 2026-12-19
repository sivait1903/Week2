from langchain_community.document_loaders import TextLoader

loader = TextLoader("sample.txt")
documents = loader.load()

print("number of documents loaded:", len(documents))
print("content:")
print(documents[0].page_content)

