import os
import re
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma


def deep_clean_text(text):
    return re.sub(r'[\x00-\x1F\x7F]', '', text)


def build_permanent_vector_db(data_folder, database_folder):
    if not os.path.exists(data_folder) or not os.listdir(data_folder):
        return None

    document_list = []
    for filename in [f for f in os.listdir(data_folder) if f.endswith(".pdf")]:
        try:
            document_list.extend(PyMuPDFLoader(os.path.join(data_folder, filename)).load())
        except Exception as e:
            print("Load failed:", filename, e)

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=150, separators=["\n\n", "\n", " ", ""]
    )

    valid_chunks = []
    for chunk in text_splitter.split_documents(document_list):
        cleaned_content = deep_clean_text(chunk.page_content)
        if cleaned_content.strip():
            chunk.page_content = cleaned_content
            valid_chunks.append(chunk)

    vector_db = Chroma(
        persist_directory=database_folder,
        embedding_function=OllamaEmbeddings(model="bge-m3:latest"),
        collection_metadata={"hnsw:space": "cosine"}
    )

    batch_size = 10
    for i in range(0, len(valid_chunks), batch_size):
        try:
            vector_db.add_documents(valid_chunks[i: i + batch_size])
        except Exception as e:
            print("Add failed:", i, e)

    return vector_db


if __name__ == "__main__":
    DATA_SOURCE_FOLDER = "our_database\database_documents"
    DATABASE_SAVE_FOLDER = "our_database\chroma_database"

    os.makedirs(DATA_SOURCE_FOLDER, exist_ok=True)
    build_permanent_vector_db(DATA_SOURCE_FOLDER, DATABASE_SAVE_FOLDER)