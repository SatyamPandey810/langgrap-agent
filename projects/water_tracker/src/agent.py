import io
import os
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyMuPDFLoader
from langchain.chains import RetrievalQA
from langchain.text_splitter import RecursiveCharacterTextSplitter
from concurrent.futures import ThreadPoolExecutor
from langchain_huggingface import HuggingFaceEmbeddings
import tempfile
import json
import PyPDF2

load_dotenv()

llm = ChatOllama(model="llama3.2", temperature=0.7)
embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


class ResumeAnalysisAgent:
    def __init__(self, api_key, cutoff_score=75):
        self.api_key = api_key
        self.cutoff_score = cutoff_score
        self.resume_text = None
        self.rag_vectorstore = None
        self.analysis_result = None
        self.jd_text = None
        self.extracted_skills = None
        self.resume_weaknesses = []
        self.resume_strengths = []
        self.improvement_suggestions = {}

    def extract_text_from_pdf(self, pdf_file):
        """Extract text from a PDF file"""

        try:
            if hasattr(pdf_file, "getvalue"):
                pdf_data = pdf_file.getvalue()
                pdf_file_like = io.BytesIO(pdf_data)
                reader = PyPDF2.PdfReader(pdf_file_like)
            else:
                reader = PyPDF2.PdfReader(pdf_file)

            text = ""

            for page in reader.pages:
                text += page.extract_text() or ""

            return text

        except Exception as e:
            print(f"Error extracting text from PDF: {e}")
            return None


def extract_text_from_txt(self, txt_file):
    """Extract text from a text file"""
    try:
        if hasattr(txt_file, "getvalue"):
            return txt_file.getvalue().decode("utf-8")
        else:
            with open(txt_file, "r", encoding="utf-8") as f:
                return f.read()
    except Exception as e:
        print(f"Error extracting text from text file: {e}")
        return ""


def extract_text_from_file(self, file):
    """Extract text from a file (PDF of TXT)"""
    if hasattr(file, "name"):
        file_extension = file.name.split(".")[-1].lower()
    else:
        file_extension = file.split(".")[-1].lower()

    if file_extension == "pdf":
        return self.extract_text_from_pdf(file)
    elif file_extension == "txt":
        return self.extract_text_from_txt(file)
    else:
        print(f"Unsupported file extension: {file_extension}")
        return ""


def create_rag_vector_store(self, text):
    """Create a vector store for RAG"""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=200, length_function=len
    )
    chunk = text_splitter.split_text(text)
    vectorstore = FAISS.from_texts(chunk, embedding)
    return vectorstore

def create_vector_store(self,text):
    """Create a simpler vector store for skill analysis"""
    embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = FAISS.from_texts([text], embedding)
    return vectorstore