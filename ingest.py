from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
import os

# Loading text
loader = TextLoader("data.txt", encoding="utf-8")
documents = loader.load()

# Spliting text
splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50
)
docs = splitter.split_documents(documents)

# embedding
embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

# Faiss Setup
vectorstore = FAISS.from_documents(docs, embeddings)

# Saveing the embeddings
vectorstore.save_local("faiss_index")

print("FAISS index built and saved.")