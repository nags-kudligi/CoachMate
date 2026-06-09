from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
import re
from langchain.schema import Document
from app.services.rag.document_loader import DocumentLoader
from app.services.rag.vector_store import VectorStore
from app.core.config import settings
import logging

logger = logging.getLogger(__name__)


class RAGPipeline:
    def __init__(self):
        self.document_loader = DocumentLoader(settings.upload_dir)
        self.vector_store = VectorStore()

    async def _keyword_fallback_from_uploads(
        self,
        query_text: str,
        max_results: int = 5,
        max_files: int = 8,
        per_file_chars: int = 14000,
        max_chunks_per_file: int = 32,
    ) -> List[Dict[str, Any]]:
        """When Chroma is empty or embedding search fails, score snippets from files in upload_dir."""
        terms = set(re.findall(r"\b\w{3,}\b", (query_text or "").lower()))
        if len(terms) < 2:
            terms = set(re.findall(r"\w+", (query_text or "").lower())) - {
                "the", "and", "for", "you", "how", "what", "why", "are", "was", "not", "but"
            }
        if not terms:
            return []

        scored: List[Tuple[float, str, str]] = []
        files = self.document_loader.list_uploaded_files()[:max_files]

        for finfo in files:
            path = finfo.get("file_path") or ""
            if not path or not Path(path).is_file():
                continue
            try:
                docs = await self.document_loader.load_document(path)
            except Exception as ex:
                logger.warning("keyword RAG skip %s: %s", path, ex)
                continue

            for doc in docs:
                text = (doc.page_content or "")[:per_file_chars]
                if len(text) < 40:
                    continue
                paras = [p.strip() for p in re.split(r"\n{2,}", text) if len(p.strip()) > 60]
                if not paras:
                    paras = [text[i : i + 700] for i in range(0, min(len(text), 7000), 500)]
                fname = doc.metadata.get("filename", Path(path).name)
                for chunk in paras[:max_chunks_per_file]:
                    low = chunk.lower()
                    overlap = sum(1 for t in terms if t in low)
                    if overlap > 0:
                        scored.append((float(overlap), chunk, fname))

        scored.sort(key=lambda x: -x[0])
        formatted: List[Dict[str, Any]] = []
        for score, content, filename in scored[:max_results]:
            formatted.append(
                {
                    "content": content,
                    "metadata": {"filename": filename, "source": "keyword_fallback"},
                    "similarity_score": score,
                    "source": filename,
                    "filename": filename,
                    "chunk_id": "keyword",
                }
            )
        return formatted
    
    async def process_document(self, file_path: str) -> Dict[str, Any]:
        """Process a document and add it to the vector store."""
        try:
            # Load document
            documents = await self.document_loader.load_document(file_path)
            
            if not documents:
                raise ValueError("No content extracted from document")
            
            # Chunk documents
            chunks = self.document_loader.chunk_documents(
                documents,
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap
            )
            
            # Add to vector store
            ids = await self.vector_store.add_documents(chunks)
            
            return {
                'success': True,
                'document_count': len(documents),
                'chunk_count': len(chunks),
                'ids': ids,
                'filename': documents[0].metadata.get('filename', 'unknown')
            }
            
        except Exception as e:
            logger.error(f"Error processing document {file_path}: {str(e)}")
            return {
                'success': False,
                'error': str(e)
            }
    
    async def query(self, 
                   query_text: str, 
                   max_results: int = 5,
                   metadata_filter: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Query the RAG system for relevant documents."""
        try:
            # Search for relevant documents
            results = await self.vector_store.similarity_search_with_score(
                query=query_text,
                k=max_results,
                filter_dict=metadata_filter
            )
            
            # Format results (Chroma returns distance; lower is better — keep raw for ordering)
            formatted_results = []
            for doc, score in results:
                formatted_results.append({
                    'content': doc.page_content,
                    'metadata': doc.metadata,
                    'similarity_score': float(score),
                    'source': doc.metadata.get('source', 'unknown'),
                    'filename': doc.metadata.get('filename', 'unknown'),
                    'chunk_id': doc.metadata.get('chunk_id', 'unknown')
                })

            if not formatted_results:
                kb = await self._keyword_fallback_from_uploads(query_text, max_results=max_results)
                if kb:
                    return {
                        'success': True,
                        'query': query_text,
                        'results': kb,
                        'total_found': len(kb),
                        'retrieval_mode': 'keyword_uploads',
                    }

            return {
                'success': True,
                'query': query_text,
                'results': formatted_results,
                'total_found': len(formatted_results)
            }

        except Exception as e:
            logger.error(f"Error querying RAG system: {e}")
            kb = await self._keyword_fallback_from_uploads(query_text, max_results=max_results)
            if kb:
                return {
                    'success': True,
                    'query': query_text,
                    'results': kb,
                    'total_found': len(kb),
                    'retrieval_mode': 'keyword_uploads_after_error',
                    'warning': str(e),
                }
            return {
                'success': False,
                'error': str(e)
            }
    
    async def delete_document(self, filename: str) -> Dict[str, Any]:
        """Delete a document from the vector store."""
        try:
            # Get documents by filename
            metadata_filter = {'filename': filename}
            documents = await self.vector_store.get_documents_by_metadata(metadata_filter)
            
            if not documents:
                return {
                    'success': False,
                    'error': f'No documents found for filename: {filename}'
                }
            
            # Extract document IDs
            ids_to_delete = []
            for doc in documents:
                chunk_id = doc.metadata.get('chunk_id')
                if chunk_id:
                    ids_to_delete.append(chunk_id)
            
            # Delete from vector store
            await self.vector_store.delete_documents(ids_to_delete)
            
            return {
                'success': True,
                'deleted_count': len(ids_to_delete),
                'filename': filename
            }
            
        except Exception as e:
            logger.error(f"Error deleting document {filename}: {str(e)}")
            return {
                'success': False,
                'error': str(e)
            }
    
    async def get_collection_stats(self) -> Dict[str, Any]:
        """Get statistics about the RAG collection."""
        try:
            stats = self.vector_store.get_collection_stats()
            
            # Add file information
            uploaded_files = self.document_loader.list_uploaded_files()
            
            return {
                **stats,
                'uploaded_files': uploaded_files,
                'file_count': len(uploaded_files)
            }
            
        except Exception as e:
            logger.error(f"Error getting collection stats: {str(e)}")
            return {
                'collection_name': settings.chroma_collection_name,
                'document_count': 0,
                'file_count': 0,
                'error': str(e)
            }
    
    async def clear_all_documents(self) -> Dict[str, Any]:
        """Clear all documents from the RAG system."""
        try:
            # Clear vector store
            await self.vector_store.clear_collection()
            
            return {
                'success': True,
                'message': 'All documents cleared from RAG system'
            }
            
        except Exception as e:
            logger.error(f"Error clearing documents: {str(e)}")
            return {
                'success': False,
                'error': str(e)
            }
    
    async def search_by_filename(self, filename: str) -> Dict[str, Any]:
        """Search for documents by filename."""
        try:
            metadata_filter = {'filename': filename}
            results = await self.vector_store.similarity_search(
                query="content from document",
                k=1000,  # Get all chunks from this file
                filter_dict=metadata_filter
            )
            
            formatted_results = []
            for doc in results:
                formatted_results.append({
                    'content': doc.page_content,
                    'metadata': doc.metadata,
                    'chunk_id': doc.metadata.get('chunk_id', 'unknown'),
                    'chunk_index': doc.metadata.get('chunk_index', 0)
                })
            
            return {
                'success': True,
                'filename': filename,
                'results': formatted_results,
                'total_found': len(formatted_results)
            }
            
        except Exception as e:
            logger.error(f"Error searching by filename {filename}: {str(e)}")
            return {
                'success': False,
                'error': str(e),
                'filename': filename,
                'results': [],
                'total_found': 0
            }
