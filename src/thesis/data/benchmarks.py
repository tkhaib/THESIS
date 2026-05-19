"""Calibrated constants for the synthetic instance: product catalogue, topics, macro priors."""

from __future__ import annotations

from typing import Final

PRODUCT_CATALOGUE: Final[list[dict]] = [
    {
        "product_id": "debit",
        "name": "Debit card",
        "description": (
            "Everyday debit card with cashback and no monthly fee. Generates "
            "interchange fees and supplies cheap demand-deposit funding to the "
            "bank's balance sheet. Targets retail customers across all income "
            "tiers."
        ),
        "pi_baseline": 6e-4,
        "monthly_margin_rub": 350.0,
        "annual_retention": 0.88,
        "horizon_months": 60,
    },
    {
        "product_id": "credit_card",
        "name": "Credit card",
        "description": (
            "Revolving credit card with grace period and reward programme. "
            "Generates interest income on revolving balances and interchange "
            "fees. Carries credit risk and consumes regulatory capital. "
            "Targets prime and near-prime consumers."
        ),
        "pi_baseline": 3e-4,
        "monthly_margin_rub": 1200.0,
        "annual_retention": 0.82,
        "horizon_months": 60,
    },
    {
        "product_id": "consumer_loan",
        "name": "Consumer loan",
        "description": (
            "Unsecured consumer instalment loan with fixed amortisation. "
            "Generates net interest margin over a 1-3 year horizon. Sensitive "
            "to unemployment for credit losses. Targets prime borrowers with "
            "specific funding needs."
        ),
        "pi_baseline": 1.5e-4,
        "monthly_margin_rub": 2500.0,
        "annual_retention": 0.65,
        "horizon_months": 24,
    },
    {
        "product_id": "mortgage",
        "name": "Mortgage",
        "description": (
            "Long-tenor secured mortgage loan for residential real estate. "
            "Generates net interest margin over 15-30 years. Cross-sells "
            "insurance and bundled services. Sensitive to house prices and the "
            "central bank key rate. Targets prime borrowers."
        ),
        "pi_baseline": 5e-5,
        "monthly_margin_rub": 4500.0,
        "annual_retention": 0.96,
        "horizon_months": 180,
    },
    {
        "product_id": "deposit",
        "name": "Term deposit",
        "description": (
            "Savings deposit with fixed term and rate. Generates net interest "
            "margin via the spread between the deposit rate and the bank's "
            "wholesale cost of funds. Sensitive to the central bank key rate. "
            "Targets savings-motivated customers across income tiers."
        ),
        "pi_baseline": 4e-4,
        "monthly_margin_rub": 200.0,
        "annual_retention": 0.78,
        "horizon_months": 60,
    },
]

PRODUCT_IDS: Final[list[str]] = [p["product_id"] for p in PRODUCT_CATALOGUE]


REFERENCE_BUDGET: Final[float] = 5_000_000.0
DEFAULT_TARGETS: Final[dict[str, int]] = {
    "debit": 5,
    "credit_card": 3,
    "consumer_loan": 2,
    "mortgage": 1,
    "deposit": 4,
}


TOPICS: Final[list[str]] = [
    "personal_finance",
    "business_news",
    "investing",
    "lifestyle",
    "gaming",
]

GROUND_TRUTH_ALIGNMENT: Final[dict[str, dict[str, float]]] = {
    "personal_finance": {
        "debit": 0.70,
        "credit_card": 0.85,
        "consumer_loan": 0.60,
        "mortgage": 0.30,
        "deposit": 0.70,
    },
    "business_news": {
        "debit": 0.50,
        "credit_card": 0.70,
        "consumer_loan": 0.50,
        "mortgage": 0.40,
        "deposit": 0.60,
    },
    "investing": {
        "debit": 0.60,
        "credit_card": 0.50,
        "consumer_loan": 0.30,
        "mortgage": 0.20,
        "deposit": 0.85,
    },
    "lifestyle": {
        "debit": 0.40,
        "credit_card": 0.50,
        "consumer_loan": 0.30,
        "mortgage": 0.10,
        "deposit": 0.30,
    },
    "gaming": {
        "debit": 0.20,
        "credit_card": 0.30,
        "consumer_loan": 0.10,
        "mortgage": -0.30,
        "deposit": 0.00,
    },
}


MACRO_INIT: Final[dict[str, float]] = {
    "key_rate": 16.0,
    "unemployment": 3.0,
    "house_price_index": 100.0,
}

MACRO_PHI: Final[dict[str, float]] = {
    "key_rate": 0.92,
    "unemployment": 0.85,
    "house_price_index": 0.95,
}

MACRO_SIGMA: Final[dict[str, float]] = {
    "key_rate": 1.5,
    "unemployment": 0.3,
    "house_price_index": 2.0,
}


PRICING_A: Final[float] = 5_000.0
PRICING_B: Final[float] = 12.0
PRICING_VIEWS_EXPONENT: Final[float] = 0.85
PRICING_NOISE_SIGMA: Final[float] = 0.2
PRICING_NOISE_TRUNC: Final[float] = 0.4
