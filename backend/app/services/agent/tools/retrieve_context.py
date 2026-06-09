from typing import Dict, Any, List
from pydantic import BaseModel, Field
from app.services.agent.tools.base_tool import BaseTool, ToolInput, ToolOutput
from app.services.rag.rag_pipeline import RAGPipeline


class RetrieveContextInput(ToolInput):
    """Input schema for retrieve_context tool."""
    query: str = Field(..., description="The query to search for relevant context")
    max_results: int = Field(default=5, description="Maximum number of results to retrieve")
    metadata_filter: Dict[str, Any] = Field(default=None, description="Optional metadata filter")


class RetrieveContextOutput(ToolOutput):
    """Output schema for retrieve_context tool."""
    retrieved_docs: List[Dict[str, Any]] = Field(default=[], description="List of retrieved documents")


class RetrieveContextTool(BaseTool):
    """Tool for retrieving relevant context from the RAG system."""
    
    def __init__(self, rag_pipeline: RAGPipeline):
        super().__init__(
            name="retrieve_context",
            description="Retrieve relevant documents and context from the knowledge base using semantic search"
        )
        self.rag_pipeline = rag_pipeline
    
    async def execute(self, input_data: Dict[str, Any]) -> RetrieveContextOutput:
        """Execute the context retrieval."""
        try:
            # Validate input
            validated_input = self.validate_input(input_data)
            
            # Query the RAG system
            response = await self.rag_pipeline.query(
                query_text=validated_input.query,
                max_results=validated_input.max_results,
                metadata_filter=validated_input.metadata_filter
            )
            
            if response['success']:
                return RetrieveContextOutput(
                    success=True,
                    data=response,
                    retrieved_docs=response['results']
                )
            else:
                return RetrieveContextOutput(
                    success=False,
                    error_message=response.get('error', 'Unknown error during context retrieval')
                )
                
        except Exception as e:
            return RetrieveContextOutput(
                success=False,
                error_message=f"Error executing retrieve_context: {str(e)}"
            )
    
    def get_input_schema(self) -> type:
        """Return the input schema for this tool."""
        return RetrieveContextInput
