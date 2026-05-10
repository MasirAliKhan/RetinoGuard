from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from hf_embeddings import load_embedding_model
from langchain_community.vectorstores import FAISS

from dotenv import load_dotenv
load_dotenv()

# Step 1: Load raw documents (PDFs and .txt in data/)
DATA_PATH = "data/"


def load_documents(data):
    pdf_loader = DirectoryLoader(
        data, glob="*.pdf", loader_cls=PyPDFLoader
    )
    txt_loader = DirectoryLoader(
        data, glob="*.txt", loader_cls=TextLoader, loader_kwargs={"encoding": "utf-8"}
    )
    documents = pdf_loader.load() + txt_loader.load()
    return documents


documents = load_documents(data=DATA_PATH)
#print("Length of PDF pages: ", len(documents))


# Step 2: Create Chunks
def create_chunks(extracted_data):
    # Split on section dividers first so "stages list" is not buried inside unrelated chunks
    # and headings like "All Stages" do not dominate retrieval alone.
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=120,
        separators=[
            "\r\n--------------------------------------------------\r\n",
            "\n--------------------------------------------------\n",
            "\n\n",
            "\n",
            " ",
            "",
        ],
    )
    text_chunks = text_splitter.split_documents(extracted_data)
    return text_chunks

text_chunks=create_chunks(extracted_data=documents)
#print("Length of Text Chunks: ", len(text_chunks))

# Step 3: Create Vector Embeddings 

embedding_model = load_embedding_model()

# Step 4: Store embeddings in FAISS
DB_FAISS_PATH="vectorstore/db_faiss"
db=FAISS.from_documents(text_chunks, embedding_model)
db.save_local(DB_FAISS_PATH)