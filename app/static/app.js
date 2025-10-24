const form = document.getElementById("ticket-form");
const subjectInput = document.getElementById("subject");
const descriptionInput = document.getElementById("description");
const submitBtn = document.getElementById("submit-btn");
const feedbackEl = document.getElementById("form-feedback");
const resultCard = document.querySelector(".result-card");
const predictedTeamEl = document.querySelector(".predicted-team");
const confidenceEl = document.querySelector(".confidence");
const probabilityListEl = document.querySelector(".probability-list");
const historyEl = document.getElementById("history");

async function fetchHistory() {
  try {
    const response = await fetch("/api/tickets");
    if (!response.ok) {
      throw new Error(`Failed to fetch history: ${response.status}`);
    }
    const data = await response.json();
    renderHistory(data.tickets);
  } catch (error) {
    console.error(error);
    historyEl.innerHTML =
      "<p class='history-error'>Could not load previous tickets.</p>";
  }
}

function renderHistory(tickets) {
  if (!tickets.length) {
    historyEl.innerHTML =
      "<p class='history-empty'>No tickets submitted yet. Your first one will appear here.</p>";
    return;
  }

  historyEl.innerHTML = tickets
    .map(
      (ticket) => `
      <article class="history-card">
        <h3>${ticket.subject ?? "Untitled ticket"}</h3>
        <p>${ticket.description}</p>
        <div class="team">Assigned to ${ticket.predicted_team}</div>
      </article>
    `
    )
    .join("");
}

function renderPrediction({ predicted_team, confidence, probabilities }) {
  predictedTeamEl.textContent = `Assigned Team: ${predicted_team}`;
  confidenceEl.textContent = `Confidence: ${confidence.toFixed(2)}%`;

  probabilityListEl.innerHTML = probabilities
    .map(
      (item) => `
      <div class="probability-item">
        <span>${item.team}</span>
        <span>${item.probability.toFixed(2)}%</span>
      </div>
    `
    )
    .join("");

  resultCard.hidden = false;
}

function setLoading(loading) {
  submitBtn.disabled = loading;
  submitBtn.textContent = loading ? "Routing..." : "Route Ticket";
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();

  const description = descriptionInput.value.trim();
  if (!description || description.length < 5) {
    feedbackEl.textContent = "Please provide a bit more detail.";
    feedbackEl.className = "form-feedback error";
    return;
  }

  setLoading(true);
  feedbackEl.textContent = "";
  feedbackEl.className = "form-feedback";

  try {
    const response = await fetch("/api/tickets", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        subject: subjectInput.value.trim() || null,
        description,
      }),
    });

    if (!response.ok) {
      const payload = await response.json().catch(() => ({}));
      const detail =
        payload.detail ?? "Unable to submit ticket. Please try again.";
      throw new Error(detail);
    }

    const data = await response.json();
    feedbackEl.textContent = "Ticket created successfully!";
    feedbackEl.className = "form-feedback success";
    renderPrediction(data);

    subjectInput.value = "";
    descriptionInput.value = "";

    await fetchHistory();
  } catch (error) {
    feedbackEl.textContent = error.message;
    feedbackEl.className = "form-feedback error";
  } finally {
    setLoading(false);
  }
});

fetchHistory();
