from sqlalchemy import Boolean, Column, DateTime, Float, Integer, String, Text, func

from .database import Base


class Ticket(Base):
    __tablename__ = "tickets"

    id = Column(Integer, primary_key=True, index=True)
    subject = Column(String(255), nullable=True)
    description = Column(Text, nullable=False)
    predicted_team = Column(String(64), nullable=False)
    confidence = Column(Float, nullable=False)
    probabilities = Column(Text, nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    correct_prediction = Column(Boolean, nullable=True)
