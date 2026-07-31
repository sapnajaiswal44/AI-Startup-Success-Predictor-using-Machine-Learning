from flask import Flask, request, jsonify
from pathlib import Path
import joblib
import pandas as pd


app = Flask(__name__)

base_dir = Path(__file__).resolve().parent.parent
model_path = base_dir / "startup_success_model.pkl"

if not model_path.exists():
    raise FileNotFoundError(f"Model file not found at {model_path}")

model = joblib.load(model_path)


def build_input_dataframe(payload: dict) -> pd.DataFrame:
    # Map incoming JSON to the columns the model expects and apply same feature engineering
    # Use defaults for missing values so the endpoint is forgiving.
    funding = float(payload.get("funding_amount_lakh_inr", payload.get("funding", 50.0)))
    number_of_founders = int(payload.get("number_of_founders", payload.get("founders", 2)))
    founder_experience_years = float(payload.get("founder_experience_years", payload.get("experience", 5.0)))
    industry = payload.get("industry", "Other")
    team_size = int(payload.get("team_size", 20))
    market_size = payload.get("market_size", "Medium")
    competition_level = payload.get("competition_level", payload.get("competition", "Medium"))
    revenue_growth_percent = float(payload.get("revenue_growth_percent", payload.get("revenue_growth", 20.0)))
    burn_rate_lakh_inr = float(payload.get("burn_rate_lakh_inr", payload.get("burn_rate", 10.0)))
    customer_rating = float(payload.get("customer_rating", 4.0))
    active_customers = int(payload.get("active_customers", 1000))
    customer_retention_percent = float(payload.get("customer_retention_percent", payload.get("retention", 70.0)))
    patent_count = int(payload.get("patent_count", payload.get("patents", 0)))
    investor_type = payload.get("investor_type", "VC")
    startup_age_years = float(payload.get("startup_age_years", payload.get("startup_age", 3.0)))
    region = payload.get("region", "Other")

    funding_per_employee = funding / (team_size + 1)
    burn_ratio = burn_rate_lakh_inr / (funding + 1)
    founder_experience_score = founder_experience_years * number_of_founders
    customer_strength = active_customers * customer_retention_percent / 100.0

    df = pd.DataFrame(
        {
            "funding_amount_lakh_inr": [funding],
            "number_of_founders": [number_of_founders],
            "founder_experience_years": [founder_experience_years],
            "industry": [industry],
            "team_size": [team_size],
            "market_size": [market_size],
            "competition_level": [competition_level],
            "revenue_growth_percent": [revenue_growth_percent],
            "burn_rate_lakh_inr": [burn_rate_lakh_inr],
            "customer_rating": [customer_rating],
            "active_customers": [active_customers],
            "customer_retention_percent": [customer_retention_percent],
            "patent_count": [patent_count],
            "investor_type": [investor_type],
            "startup_age_years": [startup_age_years],
            "region": [region],
            "funding_per_employee": [funding_per_employee],
            "burn_ratio": [burn_ratio],
            "founder_experience_score": [founder_experience_score],
            "customer_strength": [customer_strength],
        }
    )

    return df


@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        payload = request.get_json() or {}
        df = build_input_dataframe(payload)

        # Ensure model has predict_proba
        prob = None
        if hasattr(model, "predict_proba"):
            prob = float(model.predict_proba(df)[0][1])

        pred = int(model.predict(df)[0])

        return jsonify({"prediction": pred, "probability": prob}), 200

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000)
