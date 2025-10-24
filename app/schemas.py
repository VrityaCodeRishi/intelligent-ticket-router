from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, Field


class ProbabilityItem(BaseModel):
    team: str
    probability: float


class AccuracyItem(BaseModel):
    team: str
    accuracy: float


class TicketCreate(BaseModel):
    subject: Optional[str] = Field(None, max_length=255)
    description: str = Field(..., min_length=5, max_length=2000)


class TicketResponse(BaseModel):
    id: int
    subject: Optional[str]
    description: str
    predicted_team: str
    confidence: float
    probabilities: List[ProbabilityItem]
    created_at: datetime
    correct_prediction: Optional[bool] = None

    class Config:
        orm_mode = True


class TicketsListResponse(BaseModel):
    tickets: List[TicketResponse]


class FeedbackRequest(BaseModel):
    correct: bool


class FeedbackMetrics(BaseModel):
    total_feedback: int
    correct_count: int
    accuracy: Optional[float]


class MetricsResponse(BaseModel):
    train_accuracy: float
    test_accuracy: float
    per_class_accuracy: List[AccuracyItem]
    feedback_metrics: FeedbackMetrics
