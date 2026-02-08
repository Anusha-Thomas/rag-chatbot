import os
import re
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_classic.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from sentence_transformers import SentenceTransformer
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_experimental.text_splitter import SemanticChunker
from langchain_classic.prompts import ChatPromptTemplate 
from langchain_classic.schema.runnable import RunnablePassthrough
from langchain_community.chat_models import ChatOllama



loader = PyPDFLoader("Notes.pdf")
docs = loader.load()


def clean_documents(docs):
    cleaned_docs = []
    
    for doc in docs:
        text = doc.page_content

        # Remove extra newlines
        text = re.sub(r'\n+', ' ', text)

        # Remove multiple spaces
        text = re.sub(r'\s+', ' ', text)

        # Remove leading/trailing spaces
        text = text.strip()

        # Optional: remove unusual characters
        text = re.sub(r'[^\x00-\x7F]+', ' ', text)

        doc.page_content = text
        cleaned_docs.append(doc)

    return cleaned_docs

docs = clean_documents(docs)
#print("Docs cleaned successfully")

embeddings = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')

splitter = SemanticChunker(embeddings, breakpoint_threshold_amount=0.9, breakpoint_threshold_type="percentile")
texts = splitter.split_documents(docs)

vectorstore = FAISS.from_documents(texts, embedding=embeddings)

base_retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 3})


SYSTEM_PROMPT = """
You are a helpful assistant.
Use the context to answer the question in max three sentences.
If you don't know, just say don't know.

Context:
{context}
"""

prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", "{question}")
])



load_dotenv()  



llm = ChatOllama(
    model="llama3",        # or "gemma:2b"
    temperature=0.2
)

query = input("Enter the questions : ")
response = llm.invoke(query)
print("Answer:", response)
