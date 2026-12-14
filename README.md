# 🎧 Customer Support Ticket Intelligence & SLA Analytics

### NLP | Machine Learning | Ticket Classification | SLA Monitoring

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-orange?logo=scikitlearn&logoColor=white)
![NLP](https://img.shields.io/badge/NLP-TF--IDF-purple)
![Status](https://img.shields.io/badge/Project-Completed-success)

## 📌 Project Overview

Customer Support Ticket Intelligence & SLA Analytics is a Python-based customer support automation and analytics application developed using Streamlit, Natural Language Processing (NLP), and Machine Learning.

The system analyzes customer support requests, automatically categorizes tickets using TF-IDF and Logistic Regression, determines ticket priority using configurable business rules, and monitors Service Level Agreement (SLA) deadlines.

It provides an interactive dashboard that helps support teams identify overdue tickets, monitor operational performance, and organize customer support requests.

## 🎯 Problem Statement

Customer support teams frequently handle large numbers of requests across different categories and urgency levels.

Manual ticket classification and deadline monitoring can result in:

- Delayed customer responses.
- Incorrect ticket prioritization.
- Missed SLA deadlines.
- Inefficient workload management.
- Reduced customer satisfaction.

This project demonstrates how NLP, machine learning, and automated SLA monitoring can help organize and analyze customer support operations.

## ✨ Key Features

### 1. Automated Ticket Classification
- Analyze customer ticket subjects and descriptions.
- Extract text features using TF-IDF.
- Predict ticket categories using Logistic Regression.
- Display classification confidence.

### 2. Ticket Priority Management
- Identify critical support requests.
- Apply keyword-based urgency rules.
- Consider customer subscription tiers.
- Assign four priority levels: P1, P2, P3, and P4.

### 3. SLA Monitoring
- Calculate ticket age.
- Apply priority-based SLA targets.
- Identify tickets approaching their deadlines.
- Detect overdue unresolved tickets.
- Distinguish resolved and closed tickets.

### 4. Interactive Analytics Dashboard
- Total support tickets.
- Active tickets.
- SLA-breached tickets.
- Tickets at risk.
- Category distribution.
- Priority distribution.
- SLA performance visualization.

### 5. Ticket Explorer
- Filter tickets by category.
- Filter by priority.
- Filter by SLA status.
- Inspect individual ticket information.
- Review classification confidence.

### 6. Report Generation
- Upload external support ticket CSV files.
- Generate sample data automatically.
- Export filtered ticket reports.

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core application development |
| Streamlit | Interactive dashboard |
| Pandas | Data processing |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning |
| TF-IDF | Text feature extraction |
| Logistic Regression | Ticket classification |
| Plotly | Interactive data visualization |

## 🧠 Machine Learning Methodology

### TF-IDF Vectorization

Term Frequency–Inverse Document Frequency converts ticket text into numerical features that represent the importance of words and phrases.

The implementation uses unigram and bigram features.

### Logistic Regression

Logistic Regression is used to classify support requests into five categories:

- Technical
- Billing
- Account
- Delivery
- General

### Classification Confidence

The application displays the maximum predicted class probability as a confidence indicator.

This is a model output, not a guarantee that the predicted category is correct.

### Priority Classification

Priority is determined using keyword-based business rules and customer subscription tiers.

| Priority | Description |
|---|---|
| P1 - Critical | Critical operational or security-related issues |
| P2 - High | Urgent customer problems |
| P3 - Medium | Premium customer requests |
| P4 - Low | Standard support requests |

### SLA Monitoring

The demonstration uses the following configurable SLA assumptions:

| Priority | SLA Target |
|---|---:|
| P1 - Critical | 4 hours |
| P2 - High | 12 hours |
| P3 - Medium | 24 hours |
| P4 - Low | 48 hours |

Tickets are categorized as:

- **Within SLA:** Below the warning threshold.
- **At Risk:** At least 80% of the SLA time has elapsed.
- **Breached:** The SLA target has been exceeded.
- **Resolved / Closed:** The ticket is no longer active.

## 📂 Project Structure

```text
customer-support-ticket-intelligence/
│
├── app.py
│   └── Main Streamlit dashboard
│
├── ticket_engine.py
│   └── NLP classification, priority and SLA logic
│
├── data_generator.py
│   └── Sample ticket and training data generation
│
├── requirements.txt
│   └── Project dependencies
│
├── README.md
│   └── Project documentation
│
└── .gitignore
    └── Git ignored files
```

## ⚙️ System Workflow

1. Load customer support ticket data.
2. Validate the uploaded dataset.
3. Combine ticket subjects and descriptions.
4. Extract textual features using TF-IDF.
5. Classify ticket categories using Logistic Regression.
6. Assign ticket priorities using business rules.
7. Calculate ticket age and SLA utilization.
8. Identify overdue and at-risk tickets.
9. Visualize support operations through the dashboard.
10. Export ticket analytics reports.

## 📊 Dataset Description

The application supports CSV files containing:

| Column | Description |
|---|---|
| ticket_id | Unique ticket identifier |
| created_at | Ticket creation timestamp |
| subject | Customer ticket subject |
| description | Detailed customer complaint |
| customer_tier | Standard, Premium, or Enterprise |
| status | Open, In Progress, Resolved, or Closed |

A synthetic dataset generator is included for testing and demonstration.

## 🚀 Installation and Setup

### Prerequisites

- Python 3.10 or later
- Visual Studio Code
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/ayushman-ece/customer-support-ticket-intelligence.git
```

### 2. Navigate to the Project

```bash
cd customer-support-ticket-intelligence
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Environment

Windows:

```bash
.venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Application

```bash
streamlit run app.py
```

## 🧪 Testing and Validation

- Run the application with automatically generated sample data.
- Verify ticket count and active ticket metrics.
- Inspect category predictions.
- Review ticket priority classifications.
- Change ticket filters.
- Check SLA status classifications.
- Inspect individual ticket details.
- Download the ticket report.
- Upload a valid external CSV.
- Test invalid datasets and verify validation messages.

## ⚠️ Limitations

- The NLP classifier is trained on synthetic example text.
- Classification quality must be validated using real, labeled support tickets.
- Priority assignment uses keyword rules rather than a trained priority prediction model.
- SLA targets are demonstration assumptions.
- No live customer support platform integration is implemented.
- No automatic ticket status updates or notifications are implemented.
- The application does not provide user authentication.

## 🔮 Future Improvements

- Train classification models on real customer support datasets.
- Add multilingual ticket classification.
- Integrate real-time support platforms.
- Introduce automatic ticket assignment.
- Add team workload and agent performance analytics.
- Implement email and notification alerts.
- Add ticket response-time prediction.
- Integrate a persistent database.
- Introduce role-based access control.

## 👨‍💻 Author

**Ayushman Tiwari**

B.Tech – Electronics & Communication Engineering

GitHub: [@ayushman-ece](https://github.com/ayushman-ece)

Portfolio: [View GitHub Projects](https://github.com/ayushman-ece?tab=repositories)

## 📜 License

Developed for educational, learning, and portfolio purposes.

---

<div align="center">

### 🎧 Customer Support Ticket Intelligence

*Turning Customer Requests into Organized, Actionable Support Insights.*

**Developed by Ayushman Tiwari**

</div>