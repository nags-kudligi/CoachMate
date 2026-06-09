from fastapi import APIRouter, HTTPException, UploadFile, File, Depends
from typing import List, Optional
import os
import aiofiles
from pathlib import Path

from app.models.schemas import DocumentUpload, DocumentMetadata
from app.services.rag.rag_pipeline import RAGPipeline
from app.core.config import settings

router = APIRouter()

@router.post("/upload", response_model=dict)
async def upload_document(
    file: UploadFile = File(...),
    rag_pipeline: RAGPipeline = Depends()
):
    """Upload and process a document."""
    try:
        # Validate file size
        if file.size and file.size > settings.max_file_size:
            raise HTTPException(
                status_code=413,
                detail=f"File size exceeds maximum allowed size of {settings.max_file_size} bytes"
            )
        
        # Validate file type
        allowed_extensions = ['.pdf', '.txt', '.md']
        file_extension = Path(file.filename).suffix.lower()
        
        if file_extension not in allowed_extensions:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type. Allowed types: {', '.join(allowed_extensions)}"
            )
        
        # Save uploaded file
        content = await file.read()
        document_loader = rag_pipeline.document_loader
        
        file_path = await document_loader.save_uploaded_file(
            file_content=content,
            filename=file.filename
        )
        
        # Process document
        result = await rag_pipeline.process_document(file_path)
        
        if result["success"]:
            return {
                "success": True,
                "message": "Document uploaded and processed successfully",
                "filename": file.filename,
                "document_count": result["document_count"],
                "chunk_count": result["chunk_count"],
                "file_path": file_path
            }
        else:
            # Clean up uploaded file if processing failed
            try:
                os.remove(file_path)
            except:
                pass
            
            raise HTTPException(
                status_code=500,
                detail=f"Failed to process document: {result.get('error', 'Unknown error')}"
            )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/list")
async def list_documents(
    rag_pipeline: RAGPipeline = Depends()
):
    """List all uploaded documents."""
    try:
        files = rag_pipeline.document_loader.list_uploaded_files()
        stats = await rag_pipeline.get_collection_stats()
        
        return {
            "success": True,
            "documents": files,
            "total_files": len(files),
            "vector_db_stats": stats
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.delete("/{filename}")
async def delete_document(
    filename: str,
    rag_pipeline: RAGPipeline = Depends()
):
    """Delete a document from the system."""
    try:
        # Delete from vector store
        result = await rag_pipeline.delete_document(filename)
        
        if result["success"]:
            # Delete physical file
            file_path = Path(settings.upload_dir) / filename
            if file_path.exists():
                file_path.unlink()
            
            return {
                "success": True,
                "message": f"Document '{filename}' deleted successfully",
                "deleted_chunks": result["deleted_count"]
            }
        else:
            raise HTTPException(
                status_code=404,
                detail=result.get("error", f"Document '{filename}' not found")
            )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/search/{filename}")
async def search_document_content(
    filename: str,
    rag_pipeline: RAGPipeline = Depends()
):
    """Search and retrieve content from a specific document."""
    try:
        result = await rag_pipeline.search_by_filename(filename)
        
        if result["success"]:
            return result
        else:
            raise HTTPException(
                status_code=404,
                detail=result.get("error", f"Document '{filename}' not found")
            )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.delete("/clear")
async def clear_all_documents(
    rag_pipeline: RAGPipeline = Depends()
):
    """Clear all documents from the system (admin operation)."""
    try:
        result = await rag_pipeline.clear_all_documents()
        
        if result["success"]:
            # Clear upload directory
            upload_path = Path(settings.upload_dir)
            if upload_path.exists():
                for file in upload_path.glob("*"):
                    if file.is_file():
                        file.unlink()
            
            return {
                "success": True,
                "message": "All documents cleared successfully"
            }
        else:
            raise HTTPException(
                status_code=500,
                detail=result.get("error", "Failed to clear documents")
            )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
