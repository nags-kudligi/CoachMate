"""
Resume API endpoints for uploading and managing user resumes.
"""

from fastapi import APIRouter, UploadFile, File, HTTPException, Depends
from fastapi.responses import JSONResponse
import os
import uuid
from pathlib import Path
from typing import Dict, Any

from app.services.rag.resume_rag import ResumeRAGPipeline, get_resume_pipeline
from app.core.config import settings

router = APIRouter()


def get_resume_rag():
    return get_resume_pipeline()


@router.post("/upload")
async def upload_resume(
    user_id: str,
    file: UploadFile = File(...),
    resume_rag: ResumeRAGPipeline = Depends(get_resume_rag)
):
    """
    Upload and process user resume for personalized interview questions.
    
    Args:
        user_id: Unique user identifier
        file: Resume file (PDF, DOCX, or TXT)
        
    Returns:
        Processing results and extracted insights
    """
    try:
        # Validate file type
        allowed_extensions = {'.pdf', '.docx', '.doc', '.txt'}
        file_extension = Path(file.filename).suffix.lower()
        
        if file_extension not in allowed_extensions:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type. Allowed types: {', '.join(allowed_extensions)}"
            )
        
        # Generate unique filename
        unique_filename = f"{user_id}_{uuid.uuid4()}{file_extension}"
        file_path = os.path.join(settings.upload_dir, unique_filename)
        
        # Save file
        os.makedirs(settings.upload_dir, exist_ok=True)
        with open(file_path, "wb") as buffer:
            content = await file.read()
            buffer.write(content)
        
        # Process resume
        result = await resume_rag.process_resume(user_id, file_path)
        
        if result["success"]:
            return {
                "status": "success",
                "message": "Resume uploaded and processed successfully",
                "file_id": unique_filename,
                "chunks_processed": result["chunks_processed"],
                "extracted_info": result["extracted_info"]
            }
        else:
            # Clean up file on failure
            if os.path.exists(file_path):
                os.remove(file_path)
            raise HTTPException(
                status_code=500,
                detail=f"Failed to process resume: {result.get('error', 'Unknown error')}"
            )
            
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Upload failed: {str(e)}"
        )


@router.post("/generate-personalized-question")
async def generate_personalized_question(
    user_id: str,
    company: str,
    question_type: str = "behavioral",
    resume_rag: ResumeRAGPipeline = Depends(get_resume_rag)
):
    """
    Generate personalized interview question based on user's resume and company data.
    
    Args:
        user_id: Unique user identifier
        company: Target company name
        question_type: Type of question to generate
        
    Returns:
        Personalized question with context information
    """
    try:
        result = await resume_rag.generate_personalized_question(
            user_id=user_id,
            company=company,
            question_type=question_type
        )
        
        if result["success"]:
            return {
                "status": "success",
                "question": result["question"],
                "context_sources": result["context_sources"],
                "personalization_level": result["personalization_level"],
                "user_id": user_id,
                "company": company,
                "question_type": question_type
            }
        else:
            raise HTTPException(
                status_code=500,
                detail=f"Failed to generate question: {result.get('error', 'Unknown error')}"
            )
            
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Question generation failed: {str(e)}"
        )


@router.get("/stats/{user_id}")
async def get_resume_stats(
    user_id: str,
    resume_rag: ResumeRAGPipeline = Depends(get_resume_rag)
):
    """
    Get statistics about user's resume data.
    
    Args:
        user_id: Unique user identifier
        
    Returns:
        Resume processing statistics
    """
    try:
        result = await resume_rag.get_user_resume_stats(user_id)
        
        if result["success"]:
            return {
                "status": "success",
                "user_id": user_id,
                "stats": result
            }
        else:
            raise HTTPException(
                status_code=404,
                detail=f"Resume data not found: {result.get('error', 'Unknown error')}"
            )
            
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to get resume stats: {str(e)}"
        )


@router.delete("/delete/{user_id}")
async def delete_user_resume(
    user_id: str,
    resume_rag: ResumeRAGPipeline = Depends(get_resume_rag)
):
    """
    Delete all resume data for a user.
    
    Args:
        user_id: Unique user identifier
        
    Returns:
        Deletion confirmation
    """
    try:
        result = await resume_rag.delete_user_resume(user_id)
        
        if result["success"]:
            return {
                "status": "success",
                "message": result["message"],
                "deleted_count": result["deleted_count"],
                "user_id": user_id
            }
        else:
            raise HTTPException(
                status_code=500,
                detail=f"Failed to delete resume: {result.get('error', 'Unknown error')}"
            )
            
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Resume deletion failed: {str(e)}"
        )


@router.get("/check/{user_id}")
async def check_resume_exists(
    user_id: str,
    resume_rag: ResumeRAGPipeline = Depends(get_resume_rag)
):
    """
    Check if user has uploaded a resume.
    
    Args:
        user_id: Unique user identifier
        
    Returns:
        Resume existence status
    """
    try:
        result = await resume_rag.ensure_user_resume_indexed(user_id)

        chunk_count = result.get("chunk_count") or 0
        if result.get("success") and chunk_count > 0:
            return {
                "status": "success",
                "has_resume": True,
                "chunk_count": chunk_count,
                "upload_filename": result.get("upload_filename"),
            }
        return {
            "status": "success",
            "has_resume": False,
            "chunk_count": 0,
            "upload_filename": result.get("upload_filename"),
            "has_upload_file": bool(result.get("has_upload_file")),
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to check resume status: {str(e)}"
        )


@router.get("/indexed-users")
async def list_indexed_resume_users(
    resume_rag: ResumeRAGPipeline = Depends(get_resume_rag),
):
    """User IDs with indexed resume chunks (helps the browser recover a stale session id)."""
    try:
        user_ids = resume_rag.list_indexed_user_ids()
        return {"status": "success", "user_ids": user_ids}
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to list indexed resume users: {str(e)}",
        )
