# PDF handling
import fitz  # PyMuPDF (still used for some auxiliary tasks)
from langchain_community.document_loaders import PyPDFLoader
import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from langchain.text_splitter import RecursiveCharacterTextSplitter
import os
from docx import Document  # python-docx library
import logging, warnings

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore", category=UserWarning, module="pypdf")
logging.getLogger("pypdf").setLevel(logging.ERROR)

def extract_text_from_pdf(pdf_path):
    """Extract text from PDF file using PyMuPDF"""
    try:
        doc = fitz.open(pdf_path)
        text = "\n".join([page.get_text() for page in doc])
        doc.close()
        return text
    except Exception as e:
        logger.error(f"Failed to extract text from PDF {pdf_path}: {e}")
        return ""

def extract_text_from_docx(docx_path):
    """Extract text from DOCX file using python-docx"""
    try:
        doc = Document(docx_path)
        text_parts = []
        
        # Extract text from paragraphs
        for paragraph in doc.paragraphs:
            if paragraph.text.strip():
                text_parts.append(paragraph.text)
        
        # Extract text from tables
        for table in doc.tables:
            for row in table.rows:
                row_text = []
                for cell in row.cells:
                    cell_text = cell.text.strip()
                    if cell_text:
                        row_text.append(cell_text)
                if row_text:
                    text_parts.append(" | ".join(row_text))
        
        return "\n".join(text_parts)
    except Exception as e:
        logger.error(f"Failed to extract text from DOCX {docx_path}: {e}")
        return ""

def extract_text_from_file(file_path):
    """Extract text from file based on extension"""
    file_ext = os.path.splitext(file_path)[1].lower()
    
    if file_ext == '.pdf':
        return extract_text_from_pdf(file_path)
    elif file_ext == '.docx':
        return extract_text_from_docx(file_path)
    elif file_ext == '.txt':
        # Bonus: handle plain text files too
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()
        except Exception as e:
            logger.error(f"Failed to read text file {file_path}: {e}")
            return ""
    else:
        logger.warning(f"Unsupported file type: {file_ext} for file {file_path}")
        return ""

def chunk_text(text, chunk_size=2500, chunk_overlap=150):
    """Split text into chunks using LangChain's text splitter"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, 
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""]  # Better splitting points
    )
    return splitter.split_text(text)

def build_faiss_index(embeddings):
    """Build FAISS index from embeddings"""
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    return index

def save_chunks(chunks, path="index/chunks.json"):
    """Save chunks to JSON file"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding='utf-8') as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)

def get_supported_files(data_dir):
    """Get list of supported files from data directory"""
    supported_extensions = {'.pdf', '.docx', '.txt'}
    supported_files = []
    
    for filename in os.listdir(data_dir):
        file_ext = os.path.splitext(filename)[1].lower()
        if file_ext in supported_extensions:
            supported_files.append(filename)
    
    return supported_files

def main():
    data_dir = "data"
    all_chunks = []
    all_embeddings = []
    
    # Initialize sentence transformer model
    logger.info("🔄 Loading sentence transformer model...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    
    # Get all supported files
    supported_files = get_supported_files(data_dir)
    
    if not supported_files:
        logger.error(f"❌ No supported files found in {data_dir}/")
        logger.info("Supported formats: PDF (.pdf), Word (.docx), Text (.txt)")
        return
    
    logger.info(f"📁 Found {len(supported_files)} supported files")
    
    # Process each file
    for filename in supported_files:
        file_path = os.path.join(data_dir, filename)
        file_ext = os.path.splitext(filename)[1].lower()
        
        logger.info(f"📄 Processing {filename} ({file_ext.upper()})")
        
        try:
            if file_ext == '.pdf':
                # Use LangChain PyPDFLoader for consistent page metadata
                loader = PyPDFLoader(file_path)
                pages = loader.load()

                # Adjust page numbers to 1-based (PyPDFLoader already starts at 0)
                for page in pages:
                    if "page" in page.metadata and isinstance(page.metadata["page"], int):
                        page.metadata["page"] += 1

                for page in pages:
                    if not page.page_content.strip():
                        continue

                    page_chunks = chunk_text(page.page_content)
                    embeddings = model.encode(page_chunks, show_progress_bar=False)

                    for chunk_text_piece, emb in zip(page_chunks, embeddings):
                        all_chunks.append({
                            "text": chunk_text_piece,
                            "source": filename,
                            "file_type": "PDF",
                            "page": page.metadata.get("page")
                        })
                        all_embeddings.append(emb)
            else:
                text = extract_text_from_file(file_path)
                if not text.strip():
                    logger.warning(f"⚠️ No text extracted from {filename}")
                    continue
                chunks = chunk_text(text)
                embeddings = model.encode(chunks, show_progress_bar=True)
                for chunk, emb in zip(chunks, embeddings):
                    all_chunks.append({
                        "text": chunk,
                        "source": filename,
                        "file_type": file_ext.replace('.', '').upper()
                    })
                    all_embeddings.append(emb)
                
        except Exception as e:
            logger.error(f"❌ Failed to process {filename}: {e}")
            continue
    
    if not all_chunks:
        logger.error("❌ No chunks were created from any files!")
        return
    
    # Convert embeddings to numpy array
    logger.info("🔄 Building FAISS index...")
    all_embeddings = np.array(all_embeddings)
    
    # Build FAISS index
    index = build_faiss_index(all_embeddings)
    
    # Save everything
    os.makedirs("index", exist_ok=True)
    faiss.write_index(index, "index/faiss.index")
    save_chunks(all_chunks)
    
    # Print summary
    logger.info("🎉 Indexing completed successfully!")
    logger.info(f"📊 Summary:")
    logger.info(f"   • Total chunks: {len(all_chunks)}")
    logger.info(f"   • Total files: {len(supported_files)}")
    
    # File type breakdown
    file_types = {}
    for chunk in all_chunks:
        file_type = chunk['file_type']
        file_types[file_type] = file_types.get(file_type, 0) + 1
    
    for file_type, count in file_types.items():
        logger.info(f"   • {file_type} chunks: {count}")
    
    logger.info(f"💾 Index saved to: index/faiss.index")
    logger.info(f"💾 Chunks saved to: index/chunks.json")

if __name__ == "__main__":
    main()