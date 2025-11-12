from langchain_core.documents import Document
from langchain.document_loaders import TextLoader, DirectoryLoader, PyMuPDFLoader
import os
from typing import List

doc = Document(
    page_content="This is a sample document. It contains information about various topics.",
    metadata={"source": "sample_source.txt", "author": "Abdallah"},
)

os.makedirs("data/text_files", exist_ok=True)

with open("data/text_files/sample_source.txt", "w") as f:
    f.write(doc.page_content)

# loading the document into Document data structure
loader = TextLoader("data/text_files/sample_text.txt", encoding="utf-8")
documents = loader.load()  # returns List of Document objects
print(documents)  # each Document object has page_content and metadata


# we can also load a directory of text files
dir_loader = DirectoryLoader("data/text_files", 
                             glob="**/*.txt", # load all text files in the directory and subdirectories
                             loader_cls=TextLoader,
                             loader_kwargs={"encoding": "utf-8"},
                             show_progress=True)
dir_documents = dir_loader.load()
print(dir_documents)  # List of Document objects from all text files in the directory


# loading PDF files from directory
pdf_loader = DirectoryLoader('data/Research Papers',
                             glob='**/*.pdf', # load all pdf files in the directory and subdirectories
                             loader_cls=PyMuPDFLoader, # you can also use PyPDFLoader or other PDF loaders
                             #loader_kwargs={'mode': 'single'}, # 'single' or 'elements' mode
                             show_progress=True)

pdf_docs = pdf_loader.load()