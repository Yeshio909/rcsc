from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma

# 1. Load PDF
print("Loading PDF...")
loader = PyPDFLoader("Zhiyop_Data.pdf")
docs = loader.load()

# 2. Strategic Chunking 
# We'll reduce chunk_size to 800 characters to be safe
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800, 
    chunk_overlap=100
)
splits = text_splitter.split_documents(docs)
print(f"Split into {len(splits)} chunks.")

# 3. Create Vector Store with nomic-embed-text (8k context limit)
# We add "show_progress=True" to see what's happening
embeddings = OllamaEmbeddings(
    model="nomic-embed-text",
)

print("Generating embeddings... This model is much more flexible.")
vectorstore = Chroma.from_documents(
    documents=splits, 
    embedding=embeddings, 
    persist_directory="./chroma_db"
)

print("✅ Success! Database created.")
