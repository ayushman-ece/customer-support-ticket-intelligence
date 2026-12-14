import streamlit as st
import pandas as pd
import plotly.express as px

from data_generator import generate_sample_data
from ticket_engine import (
    validate_tickets,
    train_classifier,
    process_tickets
)


st.set_page_config(
    page_title="Customer Support Intelligence",
    page_icon="🎧",
    layout="wide"
)


st.title("🎧 Customer Support Ticket Intelligence")

st.caption(
    "NLP-powered ticket categorization, priority detection "
    "and SLA monitoring."
)


# Sidebar
with st.sidebar:

    st.header("Ticket Data")

    uploaded = st.file_uploader(
        "Upload support tickets CSV",
        type=["csv"]
    )

    st.divider()

    st.caption(
        "Required: ticket_id, created_at, subject, description, "
        "customer_tier, status"
    )


# Load data
try:

    tickets = (
        pd.read_csv(uploaded)
        if uploaded
        else generate_sample_data()
    )

except Exception as error:

    st.error(f"Unable to read CSV: {error}")
    st.stop()


# Validate data
errors = validate_tickets(tickets)

if errors:

    st.error("Dataset validation failed.")

    for error in errors:
        st.write(f"- {error}")

    st.stop()


# Train model
@st.cache_resource
def load_model():
    return train_classifier()


model = load_model()


# Process tickets
try:

    result = process_tickets(tickets, model)

except Exception as error:

    st.error(f"Ticket processing failed: {error}")
    st.stop()


# KPI metrics
total = len(result)

open_tickets = result["status"].isin(
    ["Open", "In Progress"]
).sum()

breached = (
    result["sla_status"] == "Breached"
).sum()

at_risk = (
    result["sla_status"] == "At Risk"
).sum()


st.subheader("Support Operations Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Tickets", total)

c2.metric("Active Tickets", int(open_tickets))

c3.metric("SLA Breached", int(breached))

c4.metric("SLA At Risk", int(at_risk))


st.divider()


# Charts
left, right = st.columns(2)

with left:

    st.subheader("Tickets by Category")

    category_counts = (
        result["category"]
        .value_counts()
        .reset_index()
    )

    category_counts.columns = [
        "Category",
        "Tickets"
    ]

    fig = px.pie(
        category_counts,
        names="Category",
        values="Tickets",
        hole=0.45
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


with right:

    st.subheader("Ticket Priority Distribution")

    priority_counts = (
        result["priority"]
        .value_counts()
        .reset_index()
    )

    priority_counts.columns = [
        "Priority",
        "Tickets"
    ]

    fig = px.bar(
        priority_counts,
        x="Priority",
        y="Tickets",
        color="Priority"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


st.divider()


# SLA analytics
st.subheader("SLA Monitoring")

sla_counts = (
    result["sla_status"]
    .value_counts()
    .reset_index()
)

sla_counts.columns = [
    "SLA Status",
    "Tickets"
]

fig = px.bar(
    sla_counts,
    x="SLA Status",
    y="Tickets",
    color="SLA Status",
    title="SLA Performance"
)

st.plotly_chart(
    fig,
    use_container_width=True
)


st.divider()


# Ticket filters
st.subheader("Ticket Explorer")

col1, col2, col3 = st.columns(3)

with col1:

    category_filter = st.selectbox(
        "Category",
        ["All"] + sorted(result["category"].unique())
    )

with col2:

    priority_filter = st.selectbox(
        "Priority",
        ["All"] + sorted(result["priority"].unique())
    )

with col3:

    sla_filter = st.selectbox(
        "SLA Status",
        ["All"] + sorted(result["sla_status"].unique())
    )


filtered = result.copy()

if category_filter != "All":

    filtered = filtered[
        filtered["category"] == category_filter
    ]

if priority_filter != "All":

    filtered = filtered[
        filtered["priority"] == priority_filter
    ]

if sla_filter != "All":

    filtered = filtered[
        filtered["sla_status"] == sla_filter
    ]


display_columns = [
    "ticket_id",
    "created_at",
    "category",
    "priority",
    "customer_tier",
    "status",
    "age_hours",
    "sla_status",
    "classification_confidence"
]

st.dataframe(
    filtered[display_columns].round(2),
    use_container_width=True,
    hide_index=True
)


st.divider()


# Ticket details
st.subheader("Ticket Details")

ticket_ids = sorted(result["ticket_id"].astype(str).unique())

selected_id = st.selectbox(
    "Select ticket",
    ticket_ids
)

ticket = result[
    result["ticket_id"].astype(str) == selected_id
].iloc[0]

st.write(f"**Subject:** {ticket['subject']}")

st.write(f"**Description:** {ticket['description']}")

d1, d2, d3 = st.columns(3)

d1.metric("Category", ticket["category"])

d2.metric("Priority", ticket["priority"])

d3.metric("SLA Status", ticket["sla_status"])

st.caption(
    f"Classification confidence: "
    f"{ticket['classification_confidence']:.1%}"
)


st.divider()


# Export
st.subheader("Export Reports")

csv = filtered.to_csv(index=False).encode("utf-8")

st.download_button(
    "Download Filtered Ticket Report",
    data=csv,
    file_name="support_ticket_report.csv",
    mime="text/csv"
)


st.caption(
    "SLA thresholds and priority rules are configurable "
    "demo assumptions. Review urgent tickets manually."
)