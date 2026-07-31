from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

base_dir = Path(__file__).resolve().parent
model_path = base_dir / "startup_success_model.pkl"

# Load Model
if not model_path.exists():
    st.error("Model file not found. Please run the training script first.")
    st.stop()

model = joblib.load(model_path)

st.title(
    "🚀 AI Startup Success Predictor"
)

st.write(
    "Predict whether a startup is likely to be successful."
)

# Input Fields

funding = st.number_input(
    "Funding Amount (Lakh INR)",
    min_value=0.0,
    value=50.0
)

founders = st.number_input(
    "Number of Founders",
    min_value=1,
    value=2
)

experience = st.number_input(
    "Founder Experience (Years)",
    min_value=0.0,
    value=5.0
)

industry = st.selectbox(
    "Industry",
    [
        "FinTech",
        "HealthTech",
        "EdTech",
        "E-Commerce",
        "SaaS",
        "AgriTech",
        "CleanTech",
        "Other"
    ]
)

team_size = st.number_input(
    "Team Size",
    min_value=1,
    value=20
)

market_size = st.selectbox(
    "Market Size",
    [
        "Small",
        "Medium",
        "Large"
    ]
)

competition = st.selectbox(
    "Competition Level",
    [
        "Low",
        "Medium",
        "High"
    ]
)

revenue_growth = st.number_input(
    "Revenue Growth (%)",
    value=20.0
)

burn_rate = st.number_input(
    "Burn Rate (Lakh INR)",
    min_value=0.0,
    value=10.0
)

customer_rating = st.slider(
    "Customer Rating",
    0.0,
    5.0,
    4.0
)

active_customers = st.number_input(
    "Active Customers",
    min_value=0,
    value=1000
)

retention = st.number_input(
    "Customer Retention (%)",
    min_value=0.0,
    max_value=100.0,
    value=70.0
)

patents = st.number_input(
    "Patent Count",
    min_value=0,
    value=2
)

investor_type = st.selectbox(
    "Investor Type",
    [
        "Angel",
        "VC",
        "Bootstrapped"
    ]
)

startup_age = st.number_input(
    "Startup Age (Years)",
    min_value=0.0,
    value=3.0
)

region = st.selectbox(
    "Region",
    [
        "Bengaluru",
        "Mumbai",
        "Delhi NCR",
        "Hyderabad",
        "Pune",
        "Chennai",
        "Other"
    ]
)

# Prediction Button

if st.button(
    "Predict Startup Success"
):

    # Feature Engineering

    funding_per_employee = (
        funding /
        (team_size + 1)
    )

    burn_ratio = (
        burn_rate /
        (funding + 1)
    )

    founder_experience_score = (
        experience *
        founders
    )

    customer_strength = (
        active_customers *
        retention / 100
    )

    input_data = pd.DataFrame(
        {
            "funding_amount_lakh_inr": [
                funding
            ],

            "number_of_founders": [
                founders
            ],

            "founder_experience_years": [
                experience
            ],

            "industry": [
                industry
            ],

            "team_size": [
                team_size
            ],

            "market_size": [
                market_size
            ],

            "competition_level": [
                competition
            ],

            "revenue_growth_percent": [
                revenue_growth
            ],

            "burn_rate_lakh_inr": [
                burn_rate
            ],

            "customer_rating": [
                customer_rating
            ],

            "active_customers": [
                active_customers
            ],

            "customer_retention_percent": [
                retention
            ],

            "patent_count": [
                patents
            ],

            "investor_type": [
                investor_type
            ],

            "startup_age_years": [
                startup_age
            ],

            "region": [
                region
            ],

            "funding_per_employee": [
                funding_per_employee
            ],

            "burn_ratio": [
                burn_ratio
            ],

            "founder_experience_score": [
                founder_experience_score
            ],

            "customer_strength": [
                customer_strength
            ]
        }
    )

    prediction = model.predict(
        input_data
    )

    probability = model.predict_proba(
        input_data
    )[0][1]

    confidence = probability * 100

    if prediction[0] == 1:

        st.success(
            "🎉 Startup is predicted to be SUCCESSFUL"
        )

    else:

        st.error(
            "⚠️ Startup is predicted to be NOT SUCCESSFUL"
        )

    st.metric(
        "Probability of Success",
        f"{confidence:.2f}%"
    )
