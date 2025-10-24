import pickle
import re
from pathlib import Path

import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

model = load_model(MODELS_DIR / "best_model.h5")

with open(MODELS_DIR / "tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

with open(MODELS_DIR / "label_encoder.pkl", "rb") as f:
    label_encoder = pickle.load(f)

with open(MODELS_DIR / "config.pkl", "rb") as f:
    config = pickle.load(f)

print(" Model and preprocessors loaded\n")


def clean_text(text: str) -> str:
    """Lowercase and remove non-alphanumeric characters."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def predict_ticket_team(ticket_text: str, show_probabilities: bool = False):
    """Predict the most suitable team for a ticket."""
    cleaned = clean_text(ticket_text)
    seq = tokenizer.texts_to_sequences([cleaned])
    padded = pad_sequences(
        seq, maxlen=config["max_len"], padding="post", truncating="post"
    )

    prediction = model.predict(padded, verbose=0)
    predicted_class = int(np.argmax(prediction, axis=1)[0])
    confidence = float(np.max(prediction) * 100)
    team_name = label_encoder.inverse_transform([predicted_class])[0]

    if show_probabilities:
        print(f"\n Ticket: '{ticket_text}'")
        print(f" Predicted Team: {team_name}")
        print(f" Confidence: {confidence:.2f}%")
        print("\n All Team Probabilities:")
        for idx, team in enumerate(label_encoder.classes_):
            prob = float(prediction[0][idx] * 100)
            bar = "█" * int(prob / 5)
            print(f"  {team:15s}: {prob:5.2f}% {bar}")

    return team_name, confidence


def main() -> None:
    print(" Testing with sample tickets:")
    print("=" * 70)

    test_tickets = [
        "VPN drops every time I try to join a client call.",
        "I need guidance on submitting my resignation paperwork.",
        "Vendor payment is still pending even after approval.",
        "Our API throws 500 errors whenever load testing runs.",
        "Office lobby badge reader stopped working today.",
        "Shipment tracking shows no scans for the last 48 hours.",
    ]

    for ticket in test_tickets:
        predict_ticket_team(ticket, show_probabilities=True)
        print("=" * 70)

    print("\n\n Interactive Mode - Enter your tickets (type 'exit' to quit):")
    while True:
        try:
            ticket = input("\nEnter ticket: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if ticket.lower() == "exit":
            break

        if ticket:
            predict_ticket_team(ticket, show_probabilities=True)


if __name__ == "__main__":
    main()
