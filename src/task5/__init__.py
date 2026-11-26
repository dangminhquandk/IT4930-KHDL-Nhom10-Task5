"""Task 5 package: Salary Interval Prediction (5a) and Demand Forecasting (5b)."""

from .config import PATHS, SEED

__all__ = ["PATHS", "SEED", "SalaryIntervalPredictor"]


def __getattr__(name: str):
    if name == "SalaryIntervalPredictor":
        from .predictor_api import SalaryIntervalPredictor

        return SalaryIntervalPredictor
    raise AttributeError(name)
