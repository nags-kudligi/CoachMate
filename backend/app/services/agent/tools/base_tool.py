from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
from pydantic import BaseModel


class ToolInput(BaseModel):
    """Base class for tool input validation."""
    pass


class ToolOutput(BaseModel):
    """Base class for tool output."""
    success: bool
    data: Optional[Any] = None
    error_message: Optional[str] = None


class BaseTool(ABC):
    """Base class for agent tools."""
    
    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description
    
    @abstractmethod
    async def execute(self, input_data: Dict[str, Any]) -> ToolOutput:
        """Execute the tool with the given input."""
        pass
    
    @abstractmethod
    def get_input_schema(self) -> type:
        """Return the Pydantic model for input validation."""
        pass
    
    def validate_input(self, input_data: Dict[str, Any]) -> ToolInput:
        """Validate input data against the tool's schema."""
        schema_class = self.get_input_schema()
        return schema_class(**input_data)
