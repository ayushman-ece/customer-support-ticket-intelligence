import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from data_generator import generate_training_data


REQUIRED_COLUMNS = [
    "ticket_id",
    "created_at",
    "subject",
    "description",
    "customer_tier",
    "status"
]


def validate_tickets(df):

    missing = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing:
        return [f"Missing columns: {', '.join(missing)}"]

    if df.empty:
        return ["Dataset contains no tickets."]

    errors = []

    if df["ticket_id"].isna().any():
        errors.append("Ticket IDs cannot be empty.")

    if df["ticket_id"].astype(str).str.strip().eq("").any():
        errors.append("Ticket IDs cannot be blank.")

    if df["ticket_id"].duplicated().any():
        errors.append("Ticket IDs must be unique.")

    for col in ["subject", "description", "status", "customer_tier"]:

        if df[col].isna().any():
            errors.append(f"{col} cannot contain empty values.")

    valid_tiers = {"Standard", "Premium", "Enterprise"}

    if not set(df["customer_tier"].dropna()).issubset(valid_tiers):
        errors.append(
            "customer_tier must be Standard, Premium, or Enterprise."
        )

    valid_statuses = {"Open", "In Progress", "Resolved", "Closed"}

    if not set(df["status"].dropna()).issubset(valid_statuses):
        errors.append(
            "status must be Open, In Progress, Resolved, or Closed."
        )

    dates = pd.to_datetime(df["created_at"], errors="coerce")

    if dates.isna().any():
        errors.append("created_at contains invalid dates.")

    if len(df) > 10000:
        errors.append("Maximum supported ticket count is 10,000.")

    return errors


def train_classifier():

    training = generate_training_data()

    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                ngram_range=(1, 2),
                sublinear_tf=True
            )
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                random_state=42
            )
        )
    ])

    model.fit(
        training["text"],
        training["category"]
    )

    return model


def predict_category(model, df):

    result = df.copy()

    text = (
        result["subject"].astype(str) + " " +
        result["description"].astype(str)
    )

    result["category"] = model.predict(text)

    probabilities = model.predict_proba(text)

    result["classification_confidence"] = probabilities.max(axis=1)

    return result


def calculate_priority(row):

    text = (
        str(row["subject"]) + " " +
        str(row["description"])
    ).lower()

    critical_words = [
        "production down",
        "security issue",
        "data loss",
        "business stopped",
        "system outage",
        "critical"
    ]

    urgent_words = [
        "urgent",
        "immediately",
        "cannot access",
        "payment failed",
        "double charged",
        "not delivered"
    ]

    if any(word in text for word in critical_words):
        return "P1 - Critical"

    if any(word in text for word in urgent_words):
        return "P2 - High"

    if row["customer_tier"] == "Enterprise":
        return "P2 - High"

    if row["customer_tier"] == "Premium":
        return "P3 - Medium"

    return "P4 - Low"


def calculate_sla(df):

    result = df.copy()

    now = pd.Timestamp.now()

    result["created_at"] = pd.to_datetime(
        result["created_at"]
    )

    # Normalize timestamps to avoid timezone comparison errors.
    if result["created_at"].dt.tz is not None:
        result["created_at"] = (
            result["created_at"].dt.tz_convert(None)
        )

    result["age_hours"] = (
        now - result["created_at"]
    ).dt.total_seconds() / 3600

    sla_hours = {
        "P1 - Critical": 4,
        "P2 - High": 12,
        "P3 - Medium": 24,
        "P4 - Low": 48
    }

    result["sla_target_hours"] = result["priority"].map(
        sla_hours
    )

    result["sla_usage_percent"] = (
        result["age_hours"] /
        result["sla_target_hours"]
    ) * 100

    closed = result["status"].isin(["Resolved", "Closed"])

    result["sla_status"] = "Within SLA"

    result.loc[
        ~closed &
        (result["sla_usage_percent"] >= 80) &
        (result["sla_usage_percent"] <= 100),
        "sla_status"
    ] = "At Risk"

    result.loc[
        ~closed &
        (result["sla_usage_percent"] > 100),
        "sla_status"
    ] = "Breached"

    result.loc[
        closed,
        "sla_status"
    ] = "Resolved / Closed"

    return result


def process_tickets(df, model):

    result = predict_category(model, df)

    result["priority"] = result.apply(
        calculate_priority,
        axis=1
    )

    result = calculate_sla(result)

    return result