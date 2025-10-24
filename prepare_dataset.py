import random
import re
from pathlib import Path

import pandas as pd

# Deterministic output for reproducibility
RANDOM_SEED = 42
random.seed(RANDOM_SEED)

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
DATASET_PATH = DATASET_DIR / "ticket_dataset.csv"

# General phrasing options reused across teams
PREFIXES = [
    "",
    "Hello team,",
    "Hi support,",
    "Heads up:",
    "FYI:",
    "Urgent:",
    "Request:",
    "Note:"
]

SUFFIXES = [
    "",
    "Please advise.",
    "Thanks in advance.",
    "Appreciate your quick response.",
    "Let me know what else you need.",
    "Thank you!",
    "This needs attention soon."
]


def normalize_sentence(text: str) -> str:
    """Clean spacing, capitalise, and ensure closing punctuation."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return text
    if text[-1] not in ".?!":
        text = f"{text}."
    return text[0].upper() + text[1:]


def add_prefix_suffix(core: str) -> str:
    """Inject optional greeting/closing phrases for additional variety."""
    prefix = random.choice(PREFIXES)
    suffix = random.choice(SUFFIXES)

    components = []
    if prefix:
        components.append(prefix.strip())
    components.append(core.strip())
    sentence = " ".join(components)

    if suffix:
        sentence = f"{sentence} {suffix.strip()}"

    return sentence.strip()


def build_ticket(team: str, config: dict) -> str:
    """Generate a single synthetic ticket for a given support team."""
    use_statement = bool(config.get("statements")) and random.random() < config.get(
        "statement_ratio", 0.25
    )

    if use_statement:
        text = random.choice(config["statements"])
        if random.random() < 0.35 and config["contexts"]:
            context = random.choice(config["contexts"])
            if context:
                text = f"{text} {context}"
        text = normalize_sentence(text)
        return add_prefix_suffix(text)

    issue = random.choice(config["issues"])
    opener = random.choice(config["openers"]).format(issue=issue)
    qualifier = random.choice(config["qualifiers"])

    text = opener
    if qualifier:
        text = f"{text} {qualifier}"

    # Optional additional context (already punctuated sentences)
    if random.random() < 0.4 and config["contexts"]:
        context = random.choice(config["contexts"])
        if context:
            text = f"{text}. {context}"

    text = normalize_sentence(text)
    return add_prefix_suffix(text)


TEAM_CONFIG = {
    "HR": {
        "openers": [
            "Need help with {issue}",
            "Can HR advise on {issue}",
            "Please guide me through {issue}",
            "I would like to discuss {issue}",
            "We must resolve {issue}",
            "Could someone assist with {issue}",
            "Looking for the process for {issue}",
            "Is there an update on {issue}",
            "How do I proceed with {issue}",
            "Requesting support regarding {issue}",
            "Trying to understand the policy on {issue}",
            "Who can approve {issue}"
        ],
        "issues": [
            "filing a harassment complaint",
            "submitting my resignation letter",
            "starting the resignation process",
            "processing an employee resignation",
            "reporting workplace bullying",
            "requesting parental leave",
            "approving paternity leave",
            "extending my maternity leave",
            "tracking overtime hours",
            "correcting the attendance log",
            "accessing benefits enrollment",
            "updating an employee contract",
            "handling a workplace conduct issue",
            "requesting emergency leave",
            "checking leave balance details",
            "planning a sabbatical leave",
            "transferring to another department",
            "starting an internal transfer",
            "getting an offer letter copy",
            "understanding the exit interview steps",
            "checking background verification status",
            "enrolling a contractor in benefits",
            "reviewing probation completion",
            "addressing a salary adjustment",
            "clarifying the promotion policy",
            "preparing onboarding paperwork",
            "assigning a mentor for a new hire",
            "handling a grievance statement",
            "processing a layoff notification",
            "issuing letters for immigration support",
            "organising performance review feedback",
            "documenting a disciplinary action",
            "discussing severance package details",
            "coordinating a back-to-work plan",
            "arranging employee assistance resources",
            "resigning from my position",
            "supporting an employee resignation",
            "resignation paperwork for a manager",
            "handling a resignation due to relocation",
            "addressing harassment from a colleague"
        ],
        "qualifiers": [
            "",
            "before next Monday",
            "for our remote employee",
            "because the portal keeps failing",
            "for the London office",
            "with confidentiality in mind",
            "to support a new manager",
            "for the upcoming quarter",
            "within this week",
            "ahead of my trip next month",
            "as quickly as possible",
            "after the reorganisation",
            "for the leadership team",
            "for our contract staff"
        ],
        "contexts": [
            "The HRIS portal keeps timing out.",
            "The employee relations inbox has not responded.",
            "I want to stay compliant with policy.",
            "The documentation online is unclear.",
            "Employees are waiting on confirmation."
        ],
        "statements": [
            "I want to resign from my position.",
            "I would like to resign immediately due to personal reasons.",
            "My colleague is harassing me at the office.",
            "I need to report harassment by my manager.",
            "There is a workplace conduct issue with my team lead.",
            "An employee plans to resign and needs guidance.",
            "We must file a harassment complaint for a teammate.",
            "I need help drafting my resignation notice.",
            "How do I submit a resignation while on leave.",
            "We received a harassment report from an employee.",
        ],
    },
    "Finance": {
        "openers": [
            "Need clarification on {issue}",
            "Can Finance review {issue}",
            "Please advise about {issue}",
            "We require assistance with {issue}",
            "Looking for the policy on {issue}",
            "Is there an update regarding {issue}",
            "Requesting approval for {issue}",
            "Trying to resolve {issue}",
            "Need someone to look into {issue}",
            "Could someone explain {issue}",
            "Following up about {issue}",
            "Who can sign off on {issue}"
        ],
        "issues": [
            "a reimbursement request stuck in workflow",
            "a delayed payroll deposit",
            "incorrect tax withholding on my payslip",
            "budget allocation for the new project",
            "vendor payment overdue notices",
            "a disputed corporate card charge",
            "closing out the quarterly expense report",
            "submitting a purchase order for approval",
            "forecasting variance explanations",
            "setting up a new vendor in the system",
            "access to the accounting dashboard",
            "travel expense claim documentation",
            "missing invoices from last month",
            "reconciling petty cash balances",
            "auditing conference expenses",
            "clarifying capital expenditure limits",
            "uploading receipts to the portal",
            "correcting a misapplied payment",
            "processing a refund to a customer",
            "checking status of my invoice submission",
            "updating billing contact details",
            "understanding VAT treatment for a purchase",
            "allocating costs between departments",
            "getting sign-off for a budget transfer",
            "resolving an accounts payable hold",
            "adjusting cost centre assignments",
            "reviewing the credit note process",
            "documenting write-off approvals",
            "preparing figures for the audit team",
            "handling an urgent wire transfer",
            "verifying exchange rates on a report",
            "fixing the financial dashboard access",
            "resubmitting rejected expense claims",
            "matching receipts to card transactions"
        ],
        "qualifiers": [
            "",
            "before close of business",
            "for the marketing department",
            "ahead of the quarterly review",
            "for our international office",
            "with correct cost centre assignment",
            "as soon as possible",
            "before we lock the books",
            "to brief leadership this afternoon",
            "for compliance purposes",
            "prior to the upcoming audit"
        ],
        "contexts": [
            "The finance portal keeps throwing errors.",
            "We're holding payments until we get clarity.",
            "Leadership is requesting updated numbers.",
            "Vendors are asking for confirmation.",
            "We need accurate reporting for stakeholders."
        ],
        "statements": [
            "Vendor payment is still pending even after approval.",
            "I need to submit travel expenses for approval.",
            "My payroll amount looks incorrect this month.",
            "Expense reimbursement has not arrived yet.",
            "Corporate card charges are showing duplicates.",
            "We need approval for a urgent purchase order.",
        ],
    },
    "IT Support": {
        "openers": [
            "Need help because {issue}",
            "Can someone fix {issue}",
            "Facing trouble where {issue}",
            "Requesting support since {issue}",
            "Could IT investigate why {issue}",
            "We are blocked because {issue}",
            "Is there a workaround when {issue}",
            "Please look into {issue}",
            "Trying to resolve why {issue}",
            "Looking for assistance because {issue}",
            "Need guidance while {issue}",
            "Experiencing problems as {issue}"
        ],
        "issues": [
            "the VPN disconnects every few minutes",
            "my laptop refuses to boot after the patch",
            "Outlook keeps prompting for my password",
            "the network printer is not appearing",
            "shared drives are suddenly inaccessible",
            "the Wi-Fi drops whenever I join calls",
            "Microsoft Teams will not launch",
            "the antivirus license shows expired",
            "my developer tools need admin rights",
            "the webcam is not detected anymore",
            "keyboard keys randomly stop responding",
            "email is not syncing on my phone",
            "the helpdesk portal shows a blank screen",
            "audio devices keep switching mid-call",
            "the docking station fails to charge",
            "monitors flicker when I connect HDMI",
            "the password reset link fails to load",
            "my cloud storage client will not sync",
            "the desktop keeps crashing on startup",
            "BI reports fail to render charts",
            "the remote desktop app freezes on login",
            "USB ports stopped working after update",
            "the internal chat keeps signing me out",
            "I cannot install required software updates",
            "Windows shows a blue screen at random",
            "Slack notifications stopped showing",
            "the fingerprint login never recognises me",
            "printer jobs remain in the queue forever",
            "the ticketing portal returns 500 errors",
            "meeting room tablet will not connect",
            "company Wi-Fi rejects my credentials",
            "our ISP router keeps rebooting itself",
            "the software catalog returns access denied",
            "my machine overheats during builds",
            "password manager browser extension fails",
            "screen sharing drops during meetings",
            "the proxy requires credentials repeatedly"
        ],
        "qualifiers": [
            "",
            "while working remotely",
            "after the latest system update",
            "since yesterday afternoon",
            "during every client demo",
            "on multiple devices",
            "only when I am on VPN",
            "after resetting the router",
            "on both Mac and Windows",
            "for our new interns",
            "when I use the meeting room setup"
        ],
        "contexts": [
            "Tried rebooting several times without success.",
            "No one else on the team can resolve it locally.",
            "The knowledge base articles did not help.",
            "We have a customer call coming up soon.",
            "Access is critical for today's deliverables."
        ],
        "statements": [
            "The VPN keeps disconnecting during meetings.",
            "My laptop refuses to boot after the patch.",
            "Outlook keeps asking for my password.",
            "Email is not syncing on my phone at all.",
            "The network printer stopped working again.",
            "The helpdesk portal throws a 500 error.",
        ],
    },
    "Technical": {
        "openers": [
            "Need engineering help because {issue}",
            "Requesting a fix since {issue}",
            "Looking for guidance while {issue}",
            "Could the platform team review why {issue}",
            "Experiencing production risk as {issue}",
            "Is there a known issue where {issue}",
            "Please investigate because {issue}",
            "Observing incidents where {issue}",
            "Need someone to debug how {issue}",
            "We cannot ship because {issue}",
            "Trying to stabilise but {issue}",
            "Release is blocked because {issue}"
        ],
        "issues": [
            "the API returns 500 errors under load",
            "our deployment pipeline fails on validation",
            "deployment fails on the staging environment",
            "deployment keeps rolling back in staging",
            "Kubernetes pods restart in a crash loop",
            "the staging database connection times out",
            "CI builds hang waiting for runners",
            "Docker images fail during vulnerability scans",
            "feature flags do not toggle correctly",
            "service discovery breaks for new instances",
            "the load balancer drops half the traffic",
            "Kafka consumers lag behind by hours",
            "Redis cache evicts critical entries",
            "unit tests flake on the new branch",
            "the GraphQL gateway rejects mutations",
            "authentication tokens expire too quickly",
            "TLS certificates are about to expire again",
            "metrics dashboards stopped receiving data",
            "the job queue grows without processing",
            "our canary deploys stay stuck in pending",
            "debug logs show repeated permission errors",
            "web sockets close unexpectedly",
            "background workers leak memory rapidly",
            "S3 uploads fail during multipart transfer",
            "DNS resolution fails inside the cluster",
            "Terraform plan fails on IAM policies",
            "helm releases roll back automatically",
            "the analytics ETL pipeline is blocked",
            "distributed tracing stops sampling events",
            "monitoring alerts trigger false positives",
            "the config service refuses write requests",
            "API throttling misclassifies legitimate calls",
            "serverless functions hit cold starts too often",
            "the build cache is constantly invalidated",
            "static assets fail integrity checks",
            "database migrations collide on schema changes",
            "release notes show deployment failed notices",
            "deployment jobs error out after tests pass"
        ],
        "qualifiers": [
            "",
            "during every nightly deployment",
            "after rolling out the latest hotfix",
            "for the payments service",
            "on the production cluster",
            "in both staging and production",
            "since we upgraded dependencies",
            "for customers in Europe",
            "while running load tests",
            "during blue/green rollout",
            "after scaling up the workers"
        ],
        "contexts": [
            "PagerDuty is already paging the on-call engineer.",
            "We have a launch deadline tomorrow.",
            "Logs and traces are attached to the ticket.",
            "Rollback is not an option without data loss.",
            "We need to communicate impact to leadership."
        ],
        "statements": [
            "API deployment failed in staging tonight.",
            "Our deployment pipeline failed in staging.",
            "The latest deployment keeps rolling back.",
            "Deployment failed right after the integration tests.",
            "Staging deployment crashed with 500 errors.",
            "Production deployment failed during rollout.",
        ],
    },
    "Operations": {
        "openers": [
            "Need coordination because {issue}",
            "Requesting an update as {issue}",
            "Looking for assistance since {issue}",
            "Please help us resolve {issue}",
            "Can operations check why {issue}",
            "Supply chain is impacted because {issue}",
            "How should we respond when {issue}",
            "We require approval while {issue}",
            "Could logistics clarify {issue}",
            "Seeking support because {issue}",
            "Trying to mitigate yet {issue}",
            "Production is behind since {issue}"
        ],
        "issues": [
            "shipment tracking shows no scans for two days",
            "inventory levels are below the safety threshold",
            "the warehouse system shows mismatched counts",
            "a supplier missed the raw material delivery",
            "the production line halted after equipment failure",
            "quality control flagged defects in the latest batch",
            "our 3PL carrier lost a high-priority package",
            "customs paperwork is holding an international order",
            "temperature logs exceeded limits in storage",
            "store replenishment orders are delayed",
            "a regional hub reached maximum capacity",
            "the returns centre is overwhelmed with packages",
            "labels printed with incorrect barcodes",
            "replacement parts have not shipped yet",
            "customer replenishment requests keep queueing",
            "maintenance approvals are still pending",
            "delivery trucks are stuck due to weather",
            "an urgent RMA needs courier pickup",
            "our packaging supplier cannot meet demand",
            "inventory reservations are not releasing",
            "the demand forecast looks inaccurate",
            "urgent order allocations require review",
            "production schedules fail to sync overnight",
            "purchase order acknowledgements are missing",
            "inter-warehouse transfer is overdue",
            "shipment is stuck in customs without updates",
            "customs clearance is holding our order",
            "import paperwork delays the shipment",
            "freight forwarding reports a customs inspection",
            "shipment remains in customs despite paperwork"
        ],
        "qualifiers": [
            "",
            "ahead of the holiday rush",
            "before end of quarter shipments",
            "for our west coast customers",
            "impacting the retail channel",
            "for a medical client",
            "due to a system outage",
            "during the night shift",
            "for the urgent backorder",
            "as production ramps up",
            "before the next planning cycle"
        ],
        "contexts": [
            "Customers are escalating the delay.",
            "We risk breaching SLAs if this continues.",
            "Regional managers need a recovery plan.",
            "The warehouse escalation hotline is already engaged.",
            "Finance is asking about the revenue impact."
        ],
        "statements": [
            "Shipment is stuck in customs and not moving.",
            "Customs has held our shipment for two days.",
            "The freight company says customs is still reviewing our order.",
            "Import paperwork is delaying the shipment.",
            "Our shipment remains in customs without any updates.",
            "Customs clearance has stalled a critical delivery.",
        ],
    },
    "Admin": {
        "openers": [
            "Need facilities help because {issue}",
            "Can the admin team resolve {issue}",
            "Please arrange assistance for {issue}",
            "Requesting support since {issue}",
            "Could someone coordinate {issue}",
            "Is there a service ticket for {issue}",
            "Looking to address {issue}",
            "Need approval to handle {issue}",
            "Checking the status of {issue}",
            "Trying to sort out {issue}",
            "Odd situation where {issue}",
            "We are stuck because {issue}"
        ],
        "issues": [
            "the office HVAC is blowing hot air again",
            "lights keep flickering in the design studio",
            "several desks need ergonomic adjustments",
            "the cafeteria vending machine is empty",
            "our copier keeps jamming on every job",
            "the lobby access badge reader is offline",
            "the main conference room projector is broken",
            "parking permits expired without renewal",
            "new hire desks need badge kits prepared",
            "courier pickup was missed for outbound packages",
            "ceiling tiles are leaking near finance",
            "the cleaning crew skipped two floors",
            "office supplies are running dangerously low",
            "front desk staffing is short this week",
            "the mailroom misplaced incoming parcels",
            "break room appliances stopped working",
            "security cameras show blank feeds",
            "reception signage still has outdated info",
            "floor plans need updating after the move",
            "disposal of old hardware is pending approval",
            "contractors require temporary badges",
            "visitor management tablets froze",
            "fire extinguishers need inspection tags",
            "conference room booking system glitches",
            "restroom maintenance tickets remain open",
            "elevator access is intermittent",
            "air conditioning stopped working in the main conference room",
            "the air conditioner suddenly shut down",
            "cooling is not working on the executive floor"
        ],
        "qualifiers": [
            "",
            "before executives arrive tomorrow",
            "for headquarters building three",
            "ahead of the client visit",
            "during the overnight shift",
            "for the new hybrid schedule",
            "since the outage over the weekend",
            "as we reopen the office",
            "before the facilities audit",
            "for the incoming cohort",
            "across multiple floors"
        ],
        "contexts": [
            "Employees have already escalated the issue.",
            "Vendors are waiting on confirmation.",
            "We need to ensure safety compliance.",
            "The facilities portal still shows pending status.",
            "Leadership wants this addressed quickly."
        ],
        "statements": [
            "Air conditioning stopped working in the conference room.",
            "The air conditioner is not cooling our floor.",
            "The HVAC system shut down during the client meeting.",
            "Our office air conditioning is completely down.",
            "Cooling in the main conference room has failed.",
            "The AC stopped working across the west wing.",
        ],
    },
}


def generate_dataset(samples_per_team: int = 1200) -> pd.DataFrame:
    tickets = []
    labels = []

    for team, cfg in TEAM_CONFIG.items():
        seen = set()
        attempts = 0
        target = samples_per_team
        max_attempts = samples_per_team * 20

        while len(seen) < target and attempts < max_attempts:
            attempts += 1
            ticket = build_ticket(team, cfg)
            if ticket not in seen:
                seen.add(ticket)

        tickets.extend(seen)
        labels.extend([team] * len(seen))

    df = pd.DataFrame({"ticket_text": tickets, "team_label": labels})
    df = df.sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)
    return df


def main() -> None:
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    df = generate_dataset()
    df.to_csv(DATASET_PATH, index=False)

    print(f"✅ Dataset created with {len(df)} tickets")
    print("\nTeam distribution:")
    print(df['team_label'].value_counts())
    print(f"\nUnique tickets: {df['ticket_text'].nunique()}")
    print(f"\nDataset saved to '{DATASET_PATH}'.")


if __name__ == "__main__":
    main()
