const form = document.getElementById("ticket-form");
const subjectInput = document.getElementById("subject");
const descriptionInput = document.getElementById("description");
const submitBtn = document.getElementById("submit-btn");
const formFeedbackEl = document.getElementById("form-feedback");

const resultCard = document.querySelector(".result-card");
const predictedTeamEl = document.querySelector(".predicted-team");
const confidenceEl = document.querySelector(".confidence");
const probabilityListEl = document.querySelector(".probability-list");

const feedbackControls = document.querySelector(".feedback-controls");
const feedbackYesBtn = document.getElementById("feedback-yes");
const feedbackNoBtn = document.getElementById("feedback-no");
const feedbackStatusEl = document.querySelector(".feedback-status");

const historyEl = document.getElementById("history");
const trainTestCanvas = document.getElementById("train-test-chart");
const perClassCanvas = document.getElementById("per-class-chart");
const feedbackSummaryEl = document.querySelector(".feedback-summary .feedback-copy");

let currentTicketId = null;
let trainTestChart = null;
let perClassChart = null;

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
    .map((ticket) => {
      const feedbackTag =
        ticket.correct_prediction === null
          ? ""
          : `<span class="feedback-tag ${
              ticket.correct_prediction ? "correct" : "incorrect"
            }">${
              ticket.correct_prediction ? "Correct" : "Incorrect"
            }</span>`;

      return `
        <article class="history-card">
          <h3>${ticket.subject ?? "Untitled ticket"}</h3>
          <p>${ticket.description}</p>
          <div class="team">
            Assigned to ${ticket.predicted_team}
            ${feedbackTag}
          </div>
        </article>
      `;
    })
    .join("");
}

function renderPrediction(ticket) {
  currentTicketId = ticket.id;

  predictedTeamEl.textContent = `Assigned Team: ${ticket.predicted_team}`;
  confidenceEl.textContent = `Confidence: ${ticket.confidence.toFixed(2)}%`;

  probabilityListEl.innerHTML = ticket.probabilities
    .map(
      (item) => `
        <div class="probability-item">
          <span>${item.team}</span>
          <span>${item.probability.toFixed(2)}%</span>
        </div>
      `
    )
    .join("");

  const hasFeedback = ticket.correct_prediction !== null;
  feedbackControls.hidden = false;
  feedbackYesBtn.disabled = hasFeedback;
  feedbackNoBtn.disabled = hasFeedback;

  if (!hasFeedback) {
    feedbackStatusEl.textContent =
      "Let us know if this routing looks correct to you.";
  } else {
    feedbackStatusEl.textContent = ticket.correct_prediction
      ? "Thanks! Marked as correctly routed."
      : "Thanks! Marked as incorrect routing.";
  }

  resultCard.hidden = false;
}

function setLoading(loading) {
  submitBtn.disabled = loading;
  submitBtn.textContent = loading ? "Routing..." : "Route Ticket";
}

async function submitFeedback(isCorrect) {
  if (!currentTicketId) return;

  feedbackYesBtn.disabled = true;
  feedbackNoBtn.disabled = true;
  feedbackStatusEl.textContent = "Saving your feedback...";

  try {
    const response = await fetch(`/api/tickets/${currentTicketId}/feedback`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ correct: isCorrect }),
    });

    if (!response.ok) {
      const payload = await response.json().catch(() => ({}));
      const detail =
        payload.detail ?? "Unable to save feedback. Please try again.";
      throw new Error(detail);
    }

    const updatedTicket = await response.json();
    renderPrediction(updatedTicket);
    await fetchHistory();
    await fetchMetrics();
  } catch (error) {
    feedbackStatusEl.textContent = error.message;
    feedbackYesBtn.disabled = false;
    feedbackNoBtn.disabled = false;
  }
}

async function fetchMetrics() {
  try {
    const response = await fetch("/api/metrics");
    if (!response.ok) {
      throw new Error(`Failed to fetch metrics: ${response.status}`);
    }
    const data = await response.json();
    updateCharts(data);
    updateFeedbackSummary(data.feedback_metrics);
  } catch (error) {
    console.error(error);
    if (feedbackSummaryEl) {
      feedbackSummaryEl.textContent = "Unable to load metrics right now.";
    }
  }
}

function updateCharts(metrics) {
  const trainTestData = [
    Number(metrics.train_accuracy.toFixed(2)),
    Number(metrics.test_accuracy.toFixed(2)),
  ];

  if (trainTestCanvas) {
    if (!trainTestChart) {
      trainTestChart = new Chart(trainTestCanvas.getContext("2d"), {
        type: "bar",
        data: {
          labels: ["Train", "Test"],
          datasets: [
            {
              label: "Accuracy (%)",
              data: trainTestData,
              backgroundColor: ["rgba(56, 189, 248, 0.6)", "rgba(14, 165, 233, 0.6)"],
              borderColor: ["rgba(56, 189, 248, 1)", "rgba(14, 165, 233, 1)"],
              borderWidth: 1,
            },
          ],
        },
        options: {
          scales: {
            y: {
              beginAtZero: true,
              max: 100,
            },
          },
        },
      });
    } else {
      trainTestChart.data.datasets[0].data = trainTestData;
      trainTestChart.update();
    }
  }

  if (perClassCanvas) {
    const labels = metrics.per_class_accuracy.map((item) => item.team);
    const values = metrics.per_class_accuracy.map((item) =>
      Number(item.accuracy.toFixed(2))
    );

    if (!perClassChart) {
      perClassChart = new Chart(perClassCanvas.getContext("2d"), {
        type: "radar",
        data: {
          labels,
          datasets: [
            {
              label: "Per-Class Accuracy (%)",
              data: values,
              backgroundColor: "rgba(14, 165, 233, 0.25)",
              borderColor: "rgba(56, 189, 248, 1)",
              borderWidth: 1.5,
              pointBackgroundColor: "rgba(56, 189, 248, 1)",
            },
          ],
        },
        options: {
          scales: {
            r: {
              suggestedMin: 0,
              suggestedMax: 100,
            },
          },
        },
      });
    } else {
      perClassChart.data.labels = labels;
      perClassChart.data.datasets[0].data = values;
      perClassChart.update();
    }
  }
}

function updateFeedbackSummary(metrics) {
  if (!feedbackSummaryEl) return;

  if (!metrics.total_feedback) {
    feedbackSummaryEl.textContent =
      "No feedback yet. Mark tickets as correct or incorrect to track real-world accuracy.";
    return;
  }

  const accuracyDisplay =
    metrics.accuracy !== null
      ? `${metrics.accuracy.toFixed(2)}%`
      : "Not enough feedback";

  feedbackSummaryEl.innerHTML = `
    Received <strong>${metrics.total_feedback}</strong> responses with <strong>${metrics.correct_count}</strong> marked correct.
    Live accuracy: <strong>${accuracyDisplay}</strong>.
  `;
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();

  const description = descriptionInput.value.trim();
  if (!description || description.length < 5) {
    formFeedbackEl.textContent = "Please provide a bit more detail.";
    formFeedbackEl.className = "form-feedback error";
    return;
  }

  setLoading(true);
  formFeedbackEl.textContent = "";
  formFeedbackEl.className = "form-feedback";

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

    const ticket = await response.json();
    formFeedbackEl.textContent = "Ticket created successfully!";
    formFeedbackEl.className = "form-feedback success";
    renderPrediction(ticket);

    subjectInput.value = "";
    descriptionInput.value = "";

    await fetchHistory();
    await fetchMetrics();
  } catch (error) {
    formFeedbackEl.textContent = error.message;
    formFeedbackEl.className = "form-feedback error";
  } finally {
    setLoading(false);
  }
});

if (feedbackYesBtn && feedbackNoBtn) {
  feedbackYesBtn.addEventListener("click", () => submitFeedback(true));
  feedbackNoBtn.addEventListener("click", () => submitFeedback(false));
}

fetchHistory();
fetchMetrics();
