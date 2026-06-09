from typing import Dict, Any, List
from pydantic import BaseModel, Field
from app.services.agent.tools.base_tool import BaseTool, ToolInput, ToolOutput
from app.services.memory.memory_manager import MemoryManager
from datetime import datetime, timedelta


class GetUserHistoryInput(ToolInput):
    """Input schema for get_user_history tool."""
    user_id: str = Field(..., description="ID of the user")
    history_type: str = Field(default="all", description="Type of history: 'all', 'preferences', 'traits', 'goals', 'triggers', 'insights', 'mood'")
    days_back: int = Field(default=30, description="Number of days to look back for history")
    limit: int = Field(default=50, description="Maximum number of items to retrieve")


class GetUserHistoryOutput(ToolOutput):
    """Output schema for get_user_history tool."""
    history_items: List[Dict[str, Any]] = Field(default=[], description="List of history items")
    summary: Dict[str, Any] = Field(default={}, description="Summary of user history")


class GetUserHistoryTool(BaseTool):
    """Tool for retrieving user history and memories."""
    
    def __init__(self, memory_manager: MemoryManager):
        super().__init__(
            name="get_user_history",
            description="Retrieve user's historical data including preferences, traits, goals, triggers, insights, and mood patterns"
        )
        self.memory_manager = memory_manager
    
    async def execute(self, input_data: Dict[str, Any]) -> GetUserHistoryOutput:
        """Execute the history retrieval."""
        try:
            # Validate input
            validated_input = self.validate_input(input_data)
            
            user_id = validated_input.user_id
            history_type = validated_input.history_type
            days_back = validated_input.days_back
            limit = validated_input.limit
            
            history_items = []
            summary = {}
            
            # Retrieve different types of history based on request
            if history_type in ["all", "preferences"]:
                preferences = await self.memory_manager.get_preferences(user_id)
                for pref in preferences:
                    history_items.append({
                        "type": "preference",
                        "data": pref,
                        "timestamp": pref.get("updated_at", datetime.utcnow())
                    })
            
            if history_type in ["all", "traits"]:
                traits = await self.memory_manager.get_traits(user_id)
                for trait in traits:
                    history_items.append({
                        "type": "trait",
                        "data": trait,
                        "timestamp": trait.get("last_updated", datetime.utcnow())
                    })
            
            if history_type in ["all", "goals"]:
                goals = await self.memory_manager.get_goals(user_id)
                for goal in goals:
                    history_items.append({
                        "type": "goal",
                        "data": goal,
                        "timestamp": goal.get("created_at", datetime.utcnow())
                    })
            
            if history_type in ["all", "triggers"]:
                triggers = await self.memory_manager.get_triggers(user_id)
                for trigger in triggers:
                    history_items.append({
                        "type": "trigger",
                        "data": trigger,
                        "timestamp": trigger.get("identified_at", datetime.utcnow())
                    })
            
            if history_type in ["all", "insights"]:
                insights = await self.memory_manager.get_insights(user_id, days_back)
                for insight in insights:
                    history_items.append({
                        "type": "insight",
                        "data": insight,
                        "timestamp": insight.get("created_at", datetime.utcnow())
                    })
            
            if history_type in ["all", "mood"]:
                mood_entries = await self.memory_manager.get_mood_history(user_id, days_back)
                for entry in mood_entries:
                    history_items.append({
                        "type": "mood",
                        "data": entry,
                        "timestamp": entry.get("timestamp", datetime.utcnow())
                    })
            
            # Sort by timestamp (most recent first) and limit
            history_items.sort(key=lambda x: x["timestamp"], reverse=True)
            if limit > 0:
                history_items = history_items[:limit]
            
            # Generate summary
            if history_type == "all":
                summary = {
                    "total_items": len(history_items),
                    "preferences_count": len([item for item in history_items if item["type"] == "preference"]),
                    "traits_count": len([item for item in history_items if item["type"] == "trait"]),
                    "goals_count": len([item for item in history_items if item["type"] == "goal"]),
                    "triggers_count": len([item for item in history_items if item["type"] == "trigger"]),
                    "insights_count": len([item for item in history_items if item["type"] == "insight"]),
                    "mood_entries_count": len([item for item in history_items if item["type"] == "mood"]),
                    "date_range": f"Last {days_back} days"
                }
            else:
                summary = {
                    "total_items": len(history_items),
                    "type": history_type,
                    "date_range": f"Last {days_back} days"
                }
            
            return GetUserHistoryOutput(
                success=True,
                data={
                    "history_items": history_items,
                    "summary": summary
                },
                history_items=history_items,
                summary=summary
            )
                
        except Exception as e:
            return GetUserHistoryOutput(
                success=False,
                error_message=f"Error executing get_user_history: {str(e)}"
            )
    
    def get_input_schema(self) -> type:
        """Return the input schema for this tool."""
        return GetUserHistoryInput
