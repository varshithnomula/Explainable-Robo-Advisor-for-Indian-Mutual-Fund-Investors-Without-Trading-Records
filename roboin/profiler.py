"""Investor profiling: risk tolerance (what you feel) and risk capacity (what you can afford).

The risk class is the LOWER of the two, the standard suitability rule: a bold investor with no
emergency fund and a 1-year goal is still treated as conservative.
"""
from dataclasses import dataclass

CLASSES = ["Conservative", "Moderately conservative", "Moderate", "Moderately aggressive", "Aggressive"]
EQUITY_TARGET = [0.15, 0.35, 0.55, 0.72, 0.85]
SATELLITE_SHARE = [0.0, 0.10, 0.20, 0.30, 0.40]   # share of the equity part held in mid/small caps

# Tolerance questions: each answer is an index 0..3 mapped to 0, 33, 67, 100.
QUESTIONS = {
    "drop_reaction": ("Your portfolio falls 20% in a month. You would...",
                      ["Sell everything", "Sell some", "Hold", "Invest more"]),
    "priority": ("What matters most?",
                 ["Protect capital", "Steady growth", "Growth", "Maximum growth"]),
    "experience": ("Investing experience",
                   ["None", "Under 2 years", "2-5 years", "Over 5 years"]),
    "max_loss": ("Largest one-year loss you could accept",
                 ["5%", "10%", "20%", "30% or more"]),
}


@dataclass
class Profile:
    tolerance: float
    capacity: float
    class_index: int
    risk_class: str
    horizon_years: float
    equity_target: float
    notes: list


def tolerance_score(answers: dict) -> float:
    vals = []
    for k in QUESTIONS:
        a = int(answers[k])
        if not 0 <= a <= 3:
            raise ValueError(f"{k}: answer must be 0..3")
        vals.append([0, 33, 67, 100][a])
    return sum(vals) / len(vals)


def _horizon_pts(y):
    return 0 if y < 1 else 20 if y < 3 else 40 if y < 5 else 70 if y < 10 else 100


def capacity_score(age, horizon_years, emergency_months, income_stable, dependants, debt_ratio) -> float:
    emer = 0 if emergency_months <= 0 else 25 if emergency_months < 3 else 60 if emergency_months < 6 else 100
    dep = 100 if dependants == 0 else 60 if dependants <= 2 else 30
    debt = 100 if debt_ratio < 0.2 else 40 if debt_ratio <= 0.4 else 0
    ag = 100 if age < 35 else 70 if age < 50 else 40 if age < 60 else 20
    return (0.30 * _horizon_pts(horizon_years) + 0.20 * emer + 0.15 * (100 if income_stable else 40)
            + 0.10 * dep + 0.15 * debt + 0.10 * ag)


def _to_class(score):
    return 0 if score < 20 else 1 if score < 40 else 2 if score < 60 else 3 if score < 80 else 4


def horizon_equity_cap(h):
    return 0.10 if h <= 2 else 0.25 if h <= 3 else 0.50 if h <= 5 else 1.0


def build_profile(answers: dict, age: int, horizon_years: float, emergency_months: float,
                  income_stable: bool, dependants: int, debt_ratio: float) -> Profile:
    tol = tolerance_score(answers)
    cap = capacity_score(age, horizon_years, emergency_months, income_stable, dependants, debt_ratio)
    idx = min(_to_class(tol), _to_class(cap))
    notes = []
    if _to_class(cap) < _to_class(tol):
        notes.append("Your capacity to bear risk is lower than your comfort with it, so capacity decided the class.")
    eq = min(EQUITY_TARGET[idx], horizon_equity_cap(horizon_years))
    if eq < EQUITY_TARGET[idx]:
        notes.append(f"Because the goal is {horizon_years:g} years away, equity is capped at {eq:.0%}.")
    if emergency_months < 3:
        notes.append("Build an emergency fund of 3-6 months of expenses before investing more.")
    return Profile(round(tol, 1), round(cap, 1), idx, CLASSES[idx], horizon_years, eq, notes)
