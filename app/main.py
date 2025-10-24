from pathlib import Path
from typing import List

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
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


@app.on_event("startup")
def on_startup() -> None:
    Base.metadata.create_all(bind=engine)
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
            )
            for ticket in tickets
        ]
    )
