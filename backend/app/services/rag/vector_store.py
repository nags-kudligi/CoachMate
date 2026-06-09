import os
import logging
from typing import List, Dict, Any, Optional
import chromadb
from langchain_community.vectorstores import Chroma
from langchain.schema import Document
from app.core.config import settings
from app.services.gemini_embeddings import GeminiEmbeddings

logger = logging.getLogger(__name__)


class VectorStore:
    def __init__(self):
        self.embeddings = GeminiEmbeddings()
        
        # Initialize Chroma client
        os.makedirs(settings.chroma_persist_directory, exist_ok=True)
        
        self.client = chromadb.PersistentClient(
            path=settings.chroma_persist_directory
        )
        
        self.collection_name = settings.chroma_collection_name
        self._vector_store = None
        # Create/bind collection early so health checks and queries agree with LangChain.
        try:
            _ = self.vector_store
        except Exception as e:
            logger.warning("Chroma vector store init deferred (will retry on use): %s", e)

    @property
    def vector_store(self) -> Chroma:
        """Lazy initialization of Chroma vector store."""
        if self._vector_store is None:
            self._vector_store = Chroma(
                client=self.client,
                collection_name=self.collection_name,
                embedding_function=self.embeddings
            )
        return self._vector_store
    
    async def add_documents(self, documents: List[Document]) -> List[str]:
        """Add documents to the vector store."""
        try:
            ids = self.vector_store.add_documents(documents)
            return ids
        except Exception as e:
            raise Exception(f"Failed to add documents to vector store: {str(e)}")
    
    async def similarity_search(self, 
                               query: str, 
                               k: int = 5,
                               filter_dict: Optional[Dict[str, Any]] = None) -> List[Document]:
        """Search for similar documents."""
        try:
            if filter_dict:
                results = self.vector_store.similarity_search(
                    query=query, 
                    k=k, 
                    filter=filter_dict
                )
            else:
                results = self.vector_store.similarity_search(query=query, k=k)
            
            return results
        except Exception as e:
            raise Exception(f"Failed to perform similarity search: {str(e)}")
    
    async def similarity_search_with_score(self, 
                                         query: str, 
                                         k: int = 5,
                                         filter_dict: Optional[Dict[str, Any]] = None) -> List[tuple]:
        """Search for similar documents with similarity scores."""
        try:
            if filter_dict:
                results = self.vector_store.similarity_search_with_score(
                    query=query, 
                    k=k, 
                    filter=filter_dict
                )
            else:
                results = self.vector_store.similarity_search_with_score(query=query, k=k)
            
            return results
        except Exception as e:
            raise Exception(f"Failed to perform similarity search with score: {str(e)}")
    
    async def delete_documents(self, ids: List[str]) -> bool:
        """Delete documents by IDs."""
        try:
            self.vector_store.delete(ids=ids)
            return True
        except Exception as e:
            raise Exception(f"Failed to delete documents: {str(e)}")
    
    async def update_document(self, 
                             document: Document, 
                             doc_id: str) -> bool:
        """Update a document in the vector store."""
        try:
            # Delete existing document
            await self.delete_documents([doc_id])
            
            # Add updated document
            await self.add_documents([document])
            return True
        except Exception as e:
            raise Exception(f"Failed to update document: {str(e)}")
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get statistics about the vector collection."""
        try:
            collection = self.client.get_or_create_collection(name=self.collection_name)
            count = collection.count()

            return {
                'collection_name': self.collection_name,
                'document_count': count,
                'persist_directory': settings.chroma_persist_directory
            }
        except Exception as e:
            return {
                'collection_name': self.collection_name,
                'document_count': 0,
                'error': str(e)
            }
    
    async def clear_collection(self) -> bool:
        """Clear all documents from the collection."""
        try:
            # Delete the collection
            self.client.delete_collection(self.collection_name)
            
            # Reset the vector store to recreate the collection
            self._vector_store = None
            
            return True
        except Exception as e:
            raise Exception(f"Failed to clear collection: {str(e)}")
    
    async def get_documents_by_metadata(self, 
                                       metadata_filter: Dict[str, Any]) -> List[Document]:
        """Get documents that match specific metadata criteria."""
        try:
            # This is a limitation of Chroma - we need to use similarity search
            # with a very generic query and then filter by metadata
            results = await self.similarity_search(
                query="behavioral coaching psychology",
                k=1000,  # Get a large number to filter from
                filter_dict=metadata_filter
            )
            
            return results
        except Exception as e:
            raise Exception(f"Failed to get documents by metadata: {str(e)}")
