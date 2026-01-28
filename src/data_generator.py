import numpy as np
import pandas as pd


def generate_synthetic_data(n_samples: int = 5000, churn_rate: float = 0.15, random_state: int = 42):
    rng = np.random.RandomState(random_state)
    tenure = rng.exponential(scale=24, size=n_samples).astype(int)
    monthly_charges = rng.normal(loc=70, scale=30, size=n_samples).clip(10, 200)
    total_charges = (tenure * monthly_charges) + rng.normal(0, 100, n_samples)
    num_services = rng.randint(1, 6, size=n_samples)
    customer_service_calls = rng.poisson(1.2, size=n_samples)
    international_plan = rng.binomial(1, 0.08, size=n_samples)
    online_security = rng.binomial(1, 0.6, size=n_samples)
    contract_type = rng.choice([0, 1, 2], size=n_samples, p=[0.6, 0.3, 0.1])  # 0=month-to-month,1=one-year,2=two-year

    # additional features
    gender = rng.binomial(1, 0.48, size=n_samples)  # 0=female,1=male
    senior_citizen = rng.binomial(1, 0.12, size=n_samples)
    partner = rng.binomial(1, 0.45, size=n_samples)
    dependents = rng.binomial(1, 0.3, size=n_samples)
    payment_method = rng.choice([0, 1, 2], size=n_samples, p=[0.5, 0.3, 0.2])  # 0=e-pay,1=mail,2=bank
    avg_call_duration = rng.normal(loc=6, scale=2, size=n_samples).clip(0.5, 30)
    data_usage = rng.normal(loc=5, scale=3, size=n_samples).clip(0, 100)  # GB per month
    tech_support = rng.binomial(1, 0.35, size=n_samples)

    # baseline churn probability influenced by features
    logit = (
        -2.0
        + 0.03 * (monthly_charges - 70)
        + 0.02 * (customer_service_calls)
        - 0.015 * tenure
        + 0.8 * international_plan
        - 0.5 * online_security
        + 0.3 * (contract_type == 0)
    )
    prob = 1 / (1 + np.exp(-logit))

    # adjust to match desired churn_rate
    prob = prob * (churn_rate / prob.mean())
    prob = np.clip(prob, 0.001, 0.99)

    churn = rng.binomial(1, prob)

    df = pd.DataFrame(
        {
            "tenure": tenure,
            "monthly_charges": monthly_charges,
            "total_charges": total_charges,
            "num_services": num_services,
            "customer_service_calls": customer_service_calls,
            "international_plan": international_plan,
            "online_security": online_security,
            "contract_type": contract_type,
            "gender": gender,
            "senior_citizen": senior_citizen,
            "partner": partner,
            "dependents": dependents,
            "payment_method": payment_method,
            "avg_call_duration": avg_call_duration,
            "data_usage": data_usage,
            "tech_support": tech_support,
            "churn": churn,
        }
    )
    return df
