from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime
from enum import Enum


class MessageType(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


class FeedbackType(str, Enum):
    POSITIVE = "positive"
    NEGATIVE = "negative"
    NEUTRAL = "neutral"


class DocumentUpload(BaseModel):
    filename: str
    content_type: str
    file_size: int


class DocumentMetadata(BaseModel):
    id: str
    filename: str
    upload_time: datetime
    chunk_count: int
    file_size: int


class ChatMessage(BaseModel):
    id: Optional[str] = None
    content: str
    message_type: MessageType
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    user_id: str
    session_id: str
    metadata: Optional[Dict[str, Any]] = None


class ChatSession(BaseModel):
    id: str
    user_id: str
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
    title: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None


class Feedback(BaseModel):
    id: Optional[str] = None
    message_id: str
    feedback_type: FeedbackType
    comment: Optional[str] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    user_id: str


class UserPreferences(BaseModel):
    user_id: str
    stress_triggers: List[str] = []
    goals: List[str] = []
    preferred_coaching_style: str = "supportive"
    communication_frequency: str = "daily"
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)


class UserTrait(BaseModel):
    user_id: str
    trait_name: str
    trait_value: float
    confidence: float
    last_updated: datetime = Field(default_factory=datetime.utcnow)


class MoodEntry(BaseModel):
    id: Optional[str] = None
    user_id: str
    mood_score: float  # 1-10 scale
    mood_tags: List[str] = []
    context: Optional[str] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class RAGQueryRequest(BaseModel):
    query: str
    max_results: int = 5
    user_id: str


class RAGQueryResponse(BaseModel):
    query: str
    results: List[Dict[str, Any]]
    total_found: int


class AgentToolRequest(BaseModel):
    tool_name: str
    parameters: Dict[str, Any]
    user_id: str


class AgentToolResponse(BaseModel):
    tool_name: str
    result: Any
    success: bool
    error_message: Optional[str] = None


class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None
    user_id: str
    company: Optional[str] = None
    include_context: bool = True
    include_memory: bool = True
    # Multi-question sessions: avoid repeating the same prompt output
    question_index: Optional[int] = None  # 1-based, e.g. 1..5
    previous_questions: Optional[List[str]] = None
    # First two session questions (of 5) use resume RAG when chunks exist; questions 3–5 are always general behavioral
    resume_based: bool = False
    # The actual interview question the user is answering (used by evaluate-answer)
    question: Optional[str] = None


class ChatResponse(BaseModel):
    response: str
    session_id: str
    message_id: str
    sources_used: List[Dict[str, Any]] = []
    tools_used: List[str] = []
    metadata: Optional[Dict[str, Any]] = None


# Interview Session Models
class InterviewQuestion(BaseModel):
    question: str
    category: str
    focus_area: str
    company_values: List[str]
    question_number: int
    company: str
    generated_at: str


class InterviewSession(BaseModel):
    session_id: str
    user_id: str
    company: str
    questions: List[InterviewQuestion]
    current_question_index: int
    answers: List[str]
    evaluations: List[Dict[str, Any]]
    started_at: datetime
    status: str  # "in_progress", "completed"


class AnswerEvaluation(BaseModel):
    question_number: int
    evaluation: Dict[str, Any]
    next_question_available: bool


class FinalAssessment(BaseModel):
    final_score: float
    performance_level: str
    strengths: List[str]
    improvement_areas: List[str]
    personalized_recommendations: List[str]
    next_steps: List[str]
    overall_feedback: str
