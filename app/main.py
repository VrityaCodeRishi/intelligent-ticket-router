from pathlib import Path
from typing import List, Tuple

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sklearn.metrics import accuracy_score
from sqlalchemy import text
from sqlalchemy.orm import Session

from . import models, schemas
from .database import Base, engine, get_db
from .services import (
    deserialize_probabilities,
    format_probabilities,
    get_classifier,
    serialize_probabilities,
)

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
TEMPLATES_DIR = BASE_DIR / "templates"

app = FastAPI(title="Intelligent Ticket Router")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
templates = Jinja2Templates(directory=TEMPLATES_DIR)


def ensure_feedback_column() -> None:
    with engine.connect() as conn:
        result = conn.execute(text("PRAGMA table_info(tickets);")).fetchall()
        column_names = {row[1] for row in result}
        if "correct_prediction" not in column_names:
            conn.execute(
                text("ALTER TABLE tickets ADD COLUMN correct_prediction BOOLEAN")
            )


@app.on_event("startup")
def on_startup() -> None:
    Base.metadata.create_all(bind=engine)
    ensure_feedback_column()
    # Initialise the classifier lazily to warm up the model on server start.
    get_classifier()


@app.get("/", response_class=HTMLResponse)
def index(request: Request) -> HTMLResponse:
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/api/tickets", response_model=schemas.TicketResponse)
def create_ticket(
    payload: schemas.TicketCreate, db: Session = Depends(get_db)
) -> schemas.TicketResponse:
    classifier = get_classifier()

    team, confidence, probabilities = classifier.predict(payload.description)

    ticket = models.Ticket(
        subject=payload.subject,
        description=payload.description,
        predicted_team=team,
        confidence=confidence,
        probabilities=serialize_probabilities(probabilities),
    )

    db.add(ticket)
    db.commit()
    db.refresh(ticket)

    return schemas.TicketResponse(
        id=ticket.id,
        subject=ticket.subject,
        description=ticket.description,
        predicted_team=ticket.predicted_team,
        confidence=round(ticket.confidence, 2),
        probabilities=format_probabilities(probabilities),
        created_at=ticket.created_at,
        correct_prediction=ticket.correct_prediction,
    )


@app.get("/api/tickets", response_model=schemas.TicketsListResponse)
def list_tickets(db: Session = Depends(get_db)) -> schemas.TicketsListResponse:
    tickets: List[models.Ticket] = (
        db.query(models.Ticket).order_by(models.Ticket.created_at.desc()).limit(25).all()
    )

    return schemas.TicketsListResponse(
        tickets=[
            schemas.TicketResponse(
                id=ticket.id,
                subject=ticket.subject,
                description=ticket.description,
                predicted_team=ticket.predicted_team,
                confidence=round(ticket.confidence, 2),
                probabilities=format_probabilities(
                    deserialize_probabilities(ticket.probabilities)
                ),
                created_at=ticket.created_at,
                correct_prediction=ticket.correct_prediction,
            )
            for ticket in tickets
        ]
    )


@app.post("/api/tickets/{ticket_id}/feedback", response_model=schemas.TicketResponse)
def submit_feedback(
    ticket_id: int, payload: schemas.FeedbackRequest, db: Session = Depends(get_db)
) -> schemas.TicketResponse:
    ticket = db.query(models.Ticket).filter(models.Ticket.id == ticket_id).first()
    if ticket is None:
        raise HTTPException(status_code=404, detail="Ticket not found")

    ticket.correct_prediction = payload.correct
    db.add(ticket)
    db.commit()
    db.refresh(ticket)

    probabilities = deserialize_probabilities(ticket.probabilities)

    return schemas.TicketResponse(
        id=ticket.id,
        subject=ticket.subject,
        description=ticket.description,
        predicted_team=ticket.predicted_team,
        confidence=round(ticket.confidence, 2),
        probabilities=format_probabilities(probabilities),
        created_at=ticket.created_at,
        correct_prediction=ticket.correct_prediction,
    )


def compute_model_metrics() -> Tuple[float, float, List[schemas.AccuracyItem]]:
    models_dir = BASE_DIR.parent / "models"
    classifier = get_classifier()
    try:
        X_train = np.load(models_dir / "X_train.npy")
        y_train = np.load(models_dir / "y_train.npy")
        X_test = np.load(models_dir / "X_test.npy")
        y_test = np.load(models_dir / "y_test.npy")
    except FileNotFoundError:
        return 0.0, 0.0, []

    train_probs = classifier.predict_batch(X_train)
    train_preds = np.argmax(train_probs, axis=1)
    train_accuracy = float(accuracy_score(y_train, train_preds) * 100)

    test_probs = classifier.predict_batch(X_test)
    test_preds = np.argmax(test_probs, axis=1)
    test_accuracy = float(accuracy_score(y_test, test_preds) * 100)

    per_class_items: List[schemas.AccuracyItem] = []
    for idx, team in enumerate(classifier.label_classes):
        mask = y_test == idx
        if mask.sum():
            per_class = float(
                (test_preds[mask] == idx).sum() / mask.sum() * 100  # type: ignore[operator]
            )
            per_class_items.append(schemas.AccuracyItem(team=team, accuracy=per_class))

    return train_accuracy, test_accuracy, per_class_items


def compute_feedback_metrics(db: Session) -> schemas.FeedbackMetrics:
    total = (
        db.query(models.Ticket)
        .filter(models.Ticket.correct_prediction.isnot(None))
        .count()
    )
    correct = (
        db.query(models.Ticket)
        .filter(models.Ticket.correct_prediction.is_(True))
        .count()
    )
    accuracy = round((correct / total) * 100, 2) if total else None
    return schemas.FeedbackMetrics(
        total_feedback=total,
        correct_count=correct,
        accuracy=accuracy,
    )


@app.get("/api/metrics", response_model=schemas.MetricsResponse)
def metrics(db: Session = Depends(get_db)) -> schemas.MetricsResponse:
    train_acc, test_acc, per_class_items = compute_model_metrics()
    feedback_metrics = compute_feedback_metrics(db)
    return schemas.MetricsResponse(
        train_accuracy=round(train_acc, 2),
        test_accuracy=round(test_acc, 2),
        per_class_accuracy=per_class_items,
        feedback_metrics=feedback_metrics,
    )
