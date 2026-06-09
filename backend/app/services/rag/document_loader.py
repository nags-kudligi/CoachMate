import os
import aiofiles
from typing import List, Dict, Any
from pathlib import Path
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from app.core.config import settings

class DocumentLoader:
    def __init__(self, upload_dir: str):
        self.upload_dir = Path(upload_dir)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        
    async def load_document(self, file_path: str) -> List[Document]:
        """Load a document from file path and return list of Document objects."""
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        file_extension = file_path.suffix.lower()
        
        if file_extension == '.pdf':
            return await self._load_pdf(file_path)
        elif file_extension in ['.txt', '.md']:
            return await self._load_text(file_path)
        else:
            raise ValueError(f"Unsupported file format: {file_extension}")
    
    async def _load_pdf(self, file_path: Path) -> List[Document]:
        """Load PDF file and extract text."""
        documents = []
        
        async with aiofiles.open(file_path, 'rb') as file:
            content = await file.read()
            
        pdf_reader = PdfReader(content)
        text_content = ""
        
        for page_num, page in enumerate(pdf_reader.pages):
            page_text = page.extract_text()
            if page_text.strip():
                text_content += f"\n--- Page {page_num + 1} ---\n{page_text}\n"
        
        if text_content.strip():
            metadata = {
                'source': str(file_path),
                'filename': file_path.name,
                'file_type': 'pdf',
                'total_pages': len(pdf_reader.pages)
            }
            documents.append(Document(page_content=text_content, metadata=metadata))
        
        return documents
    
    async def _load_text(self, file_path: Path) -> List[Document]:
        """Load text or markdown file."""
        async with aiofiles.open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            text_content = await f.read()
        doc = Document(
            page_content=text_content,
            metadata={
                "source": str(file_path),
                "filename": file_path.name,
                "file_type": file_path.suffix.lower().replace(".", "") or "txt",
            },
        )
        return [doc]
    
    def chunk_documents(self, documents: List[Document], 
                        chunk_size: int = 1000, 
                        chunk_overlap: int = 200) -> List[Document]:
        """Split documents into chunks."""
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", " ", ""]
        )
        
        chunks = text_splitter.split_documents(documents)
        
        # Add chunk metadata
        for i, chunk in enumerate(chunks):
            chunk.metadata.update({
                'chunk_id': f"{chunk.metadata.get('filename', 'unknown')}_chunk_{i}",
                'chunk_index': i,
                'total_chunks': len(chunks)
            })
        
        return chunks
    
    async def save_uploaded_file(self, file_content: bytes, filename: str) -> str:
        """Save uploaded file to upload directory."""
        file_path = self.upload_dir / filename
        
        # Ensure unique filename
        counter = 1
        original_path = file_path
        while file_path.exists():
            stem = original_path.stem
            suffix = original_path.suffix
            file_path = self.upload_dir / f"{stem}_{counter}{suffix}"
            counter += 1
        
        async with aiofiles.open(file_path, 'wb') as file:
            await file.write(file_content)
        
        return str(file_path)
    
    def list_uploaded_files(self) -> List[Dict[str, Any]]:
        """List all uploaded files with metadata."""
        files = []
        
        for file_path in self.upload_dir.iterdir():
            if file_path.is_file():
                stat = file_path.stat()
                files.append({
                    'filename': file_path.name,
                    'file_path': str(file_path),
                    'file_size': stat.st_size,
                    'created_at': stat.st_ctime,
                    'modified_at': stat.st_mtime
                })
        
        return sorted(files, key=lambda x: x['modified_at'], reverse=True)
