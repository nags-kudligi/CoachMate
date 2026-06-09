from typing import Dict, Any, List
from pydantic import BaseModel, Field
from app.services.agent.tools.base_tool import BaseTool, ToolInput, ToolOutput
from app.services.memory.memory_manager import MemoryManager
from datetime import datetime


class SaveUserMemoryInput(ToolInput):
    """Input schema for save_user_memory tool."""
    user_id: str = Field(..., description="ID of the user")
    memory_type: str = Field(..., description="Type of memory: 'preference', 'trait', 'goal', 'trigger', 'insight'")
    memory_data: Dict[str, Any] = Field(..., description="The memory data to store")
    confidence: float = Field(default=0.8, description="Confidence score for this memory (0-1)")


class SaveUserMemoryOutput(ToolOutput):
    """Output schema for save_user_memory tool."""
    memory_id: str = Field(default="", description="ID of the saved memory")


class SaveUserMemoryTool(BaseTool):
    """Tool for saving user memories and preferences."""
    
    def __init__(self, memory_manager: MemoryManager):
        super().__init__(
            name="save_user_memory",
            description="Save user memories, preferences, traits, goals, or insights to long-term memory"
        )
        self.memory_manager = memory_manager
    
    async def execute(self, input_data: Dict[str, Any]) -> SaveUserMemoryOutput:
        """Execute the memory saving."""
        try:
            # Validate input
            validated_input = self.validate_input(input_data)
            
            # Save memory based on type
            if validated_input.memory_type == "preference":
                result = await self.memory_manager.save_preference(
                    user_id=validated_input.user_id,
                    preference_data=validated_input.memory_data,
                    confidence=validated_input.confidence
                )
            elif validated_input.memory_type == "trait":
                result = await self.memory_manager.save_trait(
                    user_id=validated_input.user_id,
                    trait_name=validated_input.memory_data.get("trait_name"),
                    trait_value=validated_input.memory_data.get("trait_value"),
                    confidence=validated_input.confidence
                )
            elif validated_input.memory_type == "goal":
                result = await self.memory_manager.save_goal(
                    user_id=validated_input.user_id,
                    goal=validated_input.memory_data.get("goal"),
                    category=validated_input.memory_data.get("category", "general")
                )
            elif validated_input.memory_type == "trigger":
                result = await self.memory_manager.save_trigger(
                    user_id=validated_input.user_id,
                    trigger=validated_input.memory_data.get("trigger"),
                    severity=validated_input.memory_data.get("severity", "medium")
                )
            elif validated_input.memory_type == "insight":
                result = await self.memory_manager.save_insight(
                    user_id=validated_input.user_id,
                    insight=validated_input.memory_data.get("insight"),
                    context=validated_input.memory_data.get("context")
                )
            else:
                return SaveUserMemoryOutput(
                    success=False,
                    error_message=f"Unsupported memory type: {validated_input.memory_type}"
                )
            
            if result.get("success", False):
                return SaveUserMemoryOutput(
                    success=True,
                    data=result,
                    memory_id=result.get("memory_id", "")
                )
            else:
                return SaveUserMemoryOutput(
                    success=False,
                    error_message=result.get("error", "Unknown error saving memory")
                )
                
        except Exception as e:
            return SaveUserMemoryOutput(
                success=False,
                error_message=f"Error executing save_user_memory: {str(e)}"
            )
    
    def get_input_schema(self) -> type:
        """Return the input schema for this tool."""
        return SaveUserMemoryInput
