import os
from pypdf import PdfReader
import docx
import openpyxl
from langchain.text_splitter import RecursiveCharacterTextSplitter

def load_file(filepath):
    """Detects file type and extracts text accordingly."""
    ext = os.path.splitext(filepath)[1].lower()
    text = ""

    print(f"Attempting to read and extract text from: {filepath}")

    try:
        # --- PDF Extraction ---
        if ext == ".pdf":
            reader = PdfReader(filepath)
            for page in reader.pages:
                extracted = page.extract_text()
                if extracted:
                    text += extracted + "\n"
                    
        # --- Word Document Extraction ---
        elif ext in [".docx", ".doc"]:
            doc = docx.Document(filepath)
            for para in doc.paragraphs:
                text += para.text + "\n"
                
        # --- Excel Extraction ---
        elif ext in [".xlsx", ".xls"]:
            wb = openpyxl.load_workbook(filepath, data_only=True)
            for sheet in wb.worksheets:
                for row in sheet.iter_rows(values_only=True):
                    # Join cell values, ignoring empty cells
                    row_text = " ".join([str(cell) for cell in row if cell is not None])
                    if row_text.strip():
                        text += row_text + "\n"
                        
        # --- Plain Text Fallback ---
        elif ext == ".txt":
            with open(filepath, 'r', encoding='utf-8') as f:
                text = f.read()
                
        else:
            raise ValueError(f"Hold up. Unsupported file format: {ext}")
            
    except Exception as e:
        print(f"Error reading file {filepath}: {e}")
        raise e

    if not text.strip():
        raise ValueError("The document appears to be empty or contains unreadable images instead of text.")

    return text

def split_text(text):
    """Breaks the massive text wall into manageable chunks for the Vector Database."""
    # We use a chunk size of 1000 characters with a 200 character overlap
    # The overlap ensures we don't accidentally cut a sentence or idea in half
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    
    chunks = text_splitter.split_text(text)
    print(f"Successfully split document into {len(chunks)} chunks.")
    return chunks