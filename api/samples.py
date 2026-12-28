"""Deterministic sample datasets (mirrors datachef/ui/upload_page.py without Streamlit)."""

from __future__ import annotations

import random
from datetime import datetime, timedelta

import numpy as np
import polars as pl


def build_ecommerce_sample() -> tuple[pl.DataFrame, str]:
    n = 600
    np.random.seed(42)
    random.seed(42)

    categories = ["Electronics", "Home & Kitchen", "Apparel", "Books", "Beauty"]
    regions = ["North", "South", "East", "West", "Central"]
    segments = ["Consumer", "Corporate", "Small Business"]

    start_date = datetime(2025, 1, 1)
    dates = [(start_date + timedelta(days=int(i))).date() for i in np.random.randint(0, 180, n)]

    sales = np.round(np.random.exponential(scale=120, size=n) + 15, 2)
    sales[5] = 2850.0
    sales[12] = 3400.0

    quantities = np.random.randint(1, 10, n)
    discounts = np.round(np.random.choice([0.0, 0.05, 0.1, 0.15, 0.2, 0.3], size=n), 2)
    profits = np.round((sales * (1.0 - discounts) * 0.28) - np.random.normal(5, 2, n), 2)
    chosen_regions = [random.choice(regions) if random.random() > 0.05 else None for _ in range(n)]

    df = pl.DataFrame(
        {
            "order_id": [f"ORD-{1000 + i}" for i in range(n)],
            "order_date": dates,
            "region": chosen_regions,
            "category": [random.choice(categories) for _ in range(n)],
            "segment": [random.choice(segments) for _ in range(n)],
            "sales": sales,
            "quantity": quantities,
            "discount": discounts,
            "profit": profits,
        }
    )
    return df, "sample_ecommerce_orders.csv"


def build_titanic_sample() -> tuple[pl.DataFrame, str]:
    n = 500
    np.random.seed(42)
    random.seed(42)

    classes = [1, 2, 3]
    genders = ["male", "female"]
    ports = ["Southampton", "Cherbourg", "Queenstown"]

    pclass = np.random.choice(classes, size=n, p=[0.24, 0.21, 0.55])
    sex = np.random.choice(genders, size=n, p=[0.64, 0.36])
    raw_age = np.round(np.random.normal(29, 14, n), 1)
    clipped_age: list[float] = [float(a) if a > 1 else 1.0 for a in raw_age]
    age: list[float | None] = [a if random.random() > 0.18 else None for a in clipped_age]

    survived = []
    for p, s in zip(pclass, sex, strict=True):
        prob = 0.75 if s == "female" else 0.20
        if p == 1:
            prob += 0.20
        elif p == 3:
            prob -= 0.10
        prob = max(0.05, min(0.95, prob))
        survived.append(1 if random.random() < prob else 0)

    fares = np.round(
        np.where(
            pclass == 1,
            np.random.exponential(60, n) + 30,
            np.where(pclass == 2, np.random.exponential(20, n) + 12, np.random.exponential(8, n) + 5),
        ),
        2,
    )

    df = pl.DataFrame(
        {
            "passenger_id": list(range(1, n + 1)),
            "survived": survived,
            "pclass": pclass.tolist(),
            "sex": sex.tolist(),
            "age": age,
            "fare": fares.tolist(),
            "embark_town": [random.choice(ports) if random.random() > 0.02 else None for _ in range(n)],
        }
    )
    return df, "sample_titanic_passengers.csv"
