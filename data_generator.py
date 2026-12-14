import numpy as np
import pandas as pd


TICKET_TEMPLATES = {
    "Technical": [
        "Application crashes when I open the dashboard",
        "Unable to upload my file due to an error",
        "Software keeps freezing during operation",
        "The application is not responding",
        "Integration is failing with the API",
        "Website is showing a server error",
        "Feature is not working as expected",
    ],
    "Billing": [
        "I was charged twice for my subscription",
        "My invoice contains an incorrect amount",
        "I need a refund for my payment",
        "Payment failed but money was deducted",
        "I cannot download my billing invoice",
        "My subscription renewal amount is incorrect",
    ],
    "Account": [
        "I cannot log into my account",
        "Please help me reset my password",
        "My account has been locked",
        "I need to update my registered email",
        "Two factor authentication is not working",
        "I cannot access my profile",
    ],
    "Delivery": [
        "My order has not been delivered",
        "The shipment is delayed",
        "My package arrived damaged",
        "I received the wrong product",
        "Please provide an update on my delivery",
        "My tracking information is not updating",
    ],
    "General": [
        "I need information about your services",
        "Please explain your subscription plans",
        "I have a question about your product",
        "Where can I find your documentation",
        "I would like to speak with support",
        "Please provide more product information",
    ],
}

SEVERITY_WORDS = [
    "urgent",
    "critical",
    "immediately",
    "business stopped",
    "production down",
    "security issue",
    "data loss",
    "cannot access",
]

TIERS = ["Standard", "Premium", "Enterprise"]

STATUSES = ["Open", "In Progress", "Resolved", "Closed"]


def generate_sample_data(seed=42, count=300):

    rng = np.random.default_rng(seed)

    rows = []

    now = pd.Timestamp.now().floor("h")

    for i in range(1, count + 1):

        category = rng.choice(list(TICKET_TEMPLATES))

        subject = rng.choice(TICKET_TEMPLATES[category])

        description = (
            f"{subject}. "
            f"{rng.choice(['Please help me.', 'This needs attention.',
                           'I need a quick resolution.', 'Please investigate.'])}"
        )

        if rng.random() < 0.20:
            description += " This is urgent and requires immediate attention."

        created_at = now - pd.Timedelta(
            hours=int(rng.integers(1, 120))
        )

        rows.append({
            "ticket_id": f"TKT-{i:05d}",
            "created_at": created_at,
            "subject": subject,
            "description": description,
            "customer_tier": rng.choice(TIERS, p=[0.55, 0.30, 0.15]),
            "status": rng.choice(
                STATUSES,
                p=[0.40, 0.30, 0.20, 0.10]
            )
        })

    return pd.DataFrame(rows)


def generate_training_data():

    rows = []

    for category, templates in TICKET_TEMPLATES.items():

        for text in templates:

            variations = [
                text,
                f"Please help: {text}",
                f"Urgent support required: {text}",
                f"I am facing a problem. {text}",
                f"Customer complaint: {text}",
            ]

            for variation in variations:

                rows.append({
                    "text": variation,
                    "category": category
                })

    return pd.DataFrame(rows)