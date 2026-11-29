"""Monthly net-revenue forecasting with empirical model selection.

Approach
--------
1. Aggregate ``sales_df`` net revenue to a monthly series (incomplete trailing
   months are dropped so a partial month is never read as a collapse).
2. Evaluate a small set of statistical candidates with a rolling-origin
   backtest at the forecast horizon. Candidates include a naive run-rate
   benchmark, so a model is only chosen if it actually beats "no change".
3. Pick the candidate with the lowest backtest MAE, forecast the next
   ``horizon`` months, and build prediction intervals from that model's own
   historical backtest error magnitudes (no normality assumption).
4. Also return every candidate's forecast so decision-makers can see how much
   the models disagree, plus plain-language diagnostic notes.

Revenue is floored at zero and trend models are fit on ``log1p`` revenue so
they cannot predict negative sales.

Run as a script from the repository root::

    python -m src.forecasting
"""

from __future__ import annotations

import logging
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from src import config
from src.analysis import load_clean_data

logger = logging.getLogger(__name__)

ModelFn = Callable[[pd.Series, int], np.ndarray]
NAIVE_MODEL = "naive_last"


# --------------------------------------------------------------------------- #
# Candidate models
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ModelSpec:
    """A forecasting candidate.

    Attributes:
        name: Unique identifier.
        description: Short plain-language description.
        min_obs: Minimum number of monthly observations required.
        fn: Callable ``(train_series, horizon) -> forecast array``.
    """

    name: str
    description: str
    min_obs: int
    fn: ModelFn


def _finalise(pred: np.ndarray) -> np.ndarray:
    """Validate a forecast array and floor it at zero."""
    pred = np.asarray(pred, dtype=float)
    if not np.all(np.isfinite(pred)):
        raise ValueError("Model produced non-finite forecasts.")
    return np.clip(pred, 0.0, None)


def _naive_last(train: pd.Series, horizon: int) -> np.ndarray:
    """Repeat the most recent month (flat run-rate)."""
    return _finalise(np.repeat(float(train.iloc[-1]), horizon))


def _seasonal_naive(train: pd.Series, horizon: int) -> np.ndarray:
    """Repeat the same calendar month from last year."""
    period = config.FORECAST_SEASONAL_PERIOD
    base = train.iloc[-period:].to_numpy(dtype=float)
    return _finalise(np.array([base[i % period] for i in range(horizon)]))


def _fit_ets(
    train: pd.Series,
    horizon: int,
    *,
    trend: str | None,
    damped: bool,
    seasonal: str | None,
    log: bool,
) -> np.ndarray:
    """Fit a Holt-Winters family model and forecast ``horizon`` steps.

    Args:
        train: Monthly training series (month-start index).
        horizon: Steps ahead.
        trend: ``'add'`` or ``None``.
        damped: Dampen the trend (only with a trend).
        seasonal: ``'add'`` or ``None``.
        log: Fit on ``log1p`` values and back-transform (prevents negatives).

    Returns:
        Forecast array on the original revenue scale.
    """
    y = np.log1p(train.astype(float)) if log else train.astype(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = ExponentialSmoothing(
            y,
            trend=trend,
            damped_trend=damped and trend is not None,
            seasonal=seasonal,
            seasonal_periods=config.FORECAST_SEASONAL_PERIOD if seasonal else None,
            initialization_method="estimated",
        ).fit()
    pred = np.asarray(fit.forecast(horizon), dtype=float)
    return _finalise(np.expm1(pred) if log else pred)


def _simple_exp_smoothing(train: pd.Series, horizon: int) -> np.ndarray:
    """Simple exponential smoothing (level only, no trend or seasonality)."""
    return _fit_ets(train, horizon, trend=None, damped=False, seasonal=None, log=False)


def _log_damped_trend(train: pd.Series, horizon: int) -> np.ndarray:
    """Damped additive trend on log revenue (continues the recent growth/decline rate)."""
    return _fit_ets(train, horizon, trend="add", damped=True, seasonal=None, log=True)


def _log_damped_seasonal(train: pd.Series, horizon: int) -> np.ndarray:
    """Damped trend plus additive yearly seasonality on log revenue."""
    return _fit_ets(train, horizon, trend="add", damped=True, seasonal="add", log=True)


MODEL_REGISTRY: list[ModelSpec] = [
    ModelSpec(NAIVE_MODEL, "Flat: repeats the latest month (run-rate benchmark)", 1, _naive_last),
    ModelSpec("simple_exp_smoothing", "Smoothed level, no trend or seasonality", 3, _simple_exp_smoothing),
    ModelSpec("seasonal_naive", "Same month last year", config.FORECAST_SEASONAL_PERIOD, _seasonal_naive),
    ModelSpec("log_damped_trend", "Damped trend on log revenue", 6, _log_damped_trend),
    ModelSpec(
        "log_damped_seasonal",
        "Damped trend + yearly seasonality on log revenue",
        2 * config.FORECAST_SEASONAL_PERIOD,
        _log_damped_seasonal,
    ),
]


def get_model_specs(names: Sequence[str] | None = None) -> list[ModelSpec]:
    """Return registry entries, optionally filtered by name.

    Args:
        names: Model names to keep (default: all). The naive benchmark is always kept.

    Returns:
        List of model specs in registry order.

    Raises:
        ValueError: If a requested name is unknown.
    """
    if names is None:
        return list(MODEL_REGISTRY)
    known = {m.name for m in MODEL_REGISTRY}
    unknown = set(names) - known
    if unknown:
        raise ValueError(f"Unknown models {sorted(unknown)}; available: {sorted(known)}")
    wanted = set(names) | {NAIVE_MODEL}
    return [m for m in MODEL_REGISTRY if m.name in wanted]


# --------------------------------------------------------------------------- #
# Data preparation
# --------------------------------------------------------------------------- #
def is_last_month_complete(sales_df: pd.DataFrame) -> bool:
    """Check whether the data runs to (roughly) the end of its final month.

    Args:
        sales_df: Cleaned sales rows.

    Returns:
        True if the last order date is within the configured tolerance of month-end.
    """
    last = sales_df[config.COL_ORDER_DATE].max()
    month_end = last + pd.offsets.MonthEnd(0)
    return (month_end - last).days <= config.PARTIAL_MONTH_TOLERANCE_DAYS


def build_monthly_series(
    sales_df: pd.DataFrame,
    value_col: str = config.COL_NET_REVENUE,
    drop_incomplete_last_month: bool = True,
) -> pd.Series:
    """Aggregate sales to a continuous monthly series.

    Months without orders become zeros. If the final month is incomplete it is
    dropped (optionally), since a partial month would look like a revenue crash.

    Args:
        sales_df: Cleaned sales rows (quantity > 0).
        value_col: Column to sum per month.
        drop_incomplete_last_month: Drop the last month if the data stops early in it.

    Returns:
        Series with a month-start ``DatetimeIndex`` (freq ``MS``).
    """
    series = sales_df.set_index(config.COL_ORDER_DATE)[value_col].resample("MS").sum().astype(float)
    series.index.freq = "MS"
    series.name = value_col
    if drop_incomplete_last_month and not is_last_month_complete(sales_df):
        logger.warning("Dropping incomplete final month %s", series.index[-1].strftime("%Y-%m"))
        series = series.iloc[:-1]
    return series


# --------------------------------------------------------------------------- #
# Backtesting
# --------------------------------------------------------------------------- #
def rolling_origin_backtest(
    series: pd.Series,
    specs: Sequence[ModelSpec],
    horizon: int = config.FORECAST_HORIZON,
    min_train_months: int = config.FORECAST_MIN_TRAIN_MONTHS,
) -> pd.DataFrame:
    """Backtest candidates by repeatedly forecasting ``horizon`` months ahead.

    The training window expands one month at a time, starting at
    ``min_train_months``.

    Args:
        series: Monthly series.
        specs: Candidate models.
        horizon: Forecast horizon in months.
        min_train_months: Size of the first training window.

    Returns:
        Long DataFrame: model, origin (last training month), step (1..horizon),
        target_month, actual, forecast.

    Raises:
        ValueError: If the history is too short for even one backtest origin.
    """
    n = len(series)
    if n < min_train_months + horizon:
        raise ValueError(
            f"Need at least {min_train_months + horizon} months of history for backtesting; have {n}."
        )
    rows: list[dict[str, object]] = []
    for end in range(min_train_months, n - horizon + 1):
        train, test = series.iloc[:end], series.iloc[end : end + horizon]
        for spec in specs:
            if len(train) < spec.min_obs:
                continue
            try:
                pred = spec.fn(train, horizon)
            except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                logger.warning("Model %s failed at origin %s: %s", spec.name, train.index[-1].date(), exc)
                continue
            for step, ((month, actual), fc) in enumerate(zip(test.items(), pred), start=1):
                rows.append(
                    {
                        "model": spec.name,
                        "origin": train.index[-1],
                        "step": step,
                        "target_month": month,
                        "actual": float(actual),
                        "forecast": float(fc),
                    }
                )
    return pd.DataFrame(rows)


def score_backtest(backtest: pd.DataFrame) -> pd.DataFrame:
    """Summarise backtest accuracy per model.

    Models that could not be evaluated on every origin are excluded so scores
    are comparable.

    Args:
        backtest: Output of :func:`rolling_origin_backtest`.

    Returns:
        DataFrame sorted by MAE with n_origins, mae, rmse, mape, bias
        (mean forecast - actual; positive = over-forecasting) and relative_mae
        (MAE divided by the naive benchmark's MAE; below 1 beats naive).
    """
    bt = backtest.assign(
        error=lambda d: d["forecast"] - d["actual"],
        abs_error=lambda d: (d["forecast"] - d["actual"]).abs(),
        pct_error=lambda d: d["abs_error"] / d["actual"].replace(0, np.nan),
    )
    scores = bt.groupby("model", sort=False).agg(
        n_origins=("origin", "nunique"),
        mae=("abs_error", "mean"),
        rmse=("error", lambda e: float(np.sqrt(np.mean(np.square(e))))),
        mape=("pct_error", "mean"),
        bias=("error", "mean"),
    )
    full = scores["n_origins"].max()
    dropped = scores.index[scores["n_origins"] < full].tolist()
    if dropped:
        logger.warning("Excluding models not evaluated on every origin: %s", dropped)
        scores = scores[scores["n_origins"] == full]
    if NAIVE_MODEL in scores.index:
        scores["relative_mae"] = scores["mae"] / scores.loc[NAIVE_MODEL, "mae"]
    else:
        scores["relative_mae"] = np.nan
    return scores.sort_values("mae", kind="stable").reset_index()


def select_best_model(scores: pd.DataFrame) -> str:
    """Return the model name with the lowest backtest MAE.

    Args:
        scores: Output of :func:`score_backtest`.
    """
    return str(scores.iloc[0]["model"])


# --------------------------------------------------------------------------- #
# Forecast + intervals
# --------------------------------------------------------------------------- #
def interval_half_widths(
    backtest: pd.DataFrame,
    model: str,
    horizon: int,
    level: float = config.FORECAST_INTERVAL_LEVEL,
    min_obs_per_step: int = 5,
) -> pd.Series:
    """Derive prediction-interval half-widths (log scale) from backtest errors.

    The width at each step is the ``level`` quantile of
    ``|log((actual + 1) / (forecast + 1))|`` over the model's backtest errors, so
    the interval is symmetric in log terms and covers ``level`` of historical
    outcomes. It deliberately does not inherit the backtest's directional bias
    (e.g. a period of steady decline), which would understate upside risk.
    Steps with fewer than ``min_obs_per_step`` errors borrow the pooled errors.

    Args:
        backtest: Output of :func:`rolling_origin_backtest`.
        model: Model whose errors to use.
        horizon: Forecast horizon.
        level: Target coverage (e.g. 0.8 for an 80% interval).
        min_obs_per_step: Minimum errors required to use step-specific quantiles.

    Returns:
        Series indexed by step (1..horizon) of log half-widths.
    """
    bt = backtest[backtest["model"] == model].copy()
    bt["abs_log_error"] = np.log((bt["actual"] + 1.0) / (bt["forecast"] + 1.0)).abs()
    widths = {}
    for step in range(1, horizon + 1):
        errors = bt.loc[bt["step"] == step, "abs_log_error"]
        if len(errors) < min_obs_per_step:
            errors = bt["abs_log_error"]
        widths[step] = float(errors.quantile(level))
    return pd.Series(widths, name="log_half_width")


def forecast_next(series: pd.Series, spec: ModelSpec, horizon: int) -> pd.Series:
    """Forecast the next ``horizon`` months with one model.

    Args:
        series: Monthly history.
        spec: Model to use.
        horizon: Months ahead.

    Returns:
        Forecast indexed by future month starts.
    """
    index = pd.date_range(series.index[-1] + pd.offsets.MonthBegin(1), periods=horizon, freq="MS")
    return pd.Series(spec.fn(series, horizon), index=index, name=spec.name)


@dataclass(frozen=True)
class ForecastResult:
    """Container for forecasting outputs.

    Attributes:
        model_name: Selected (lowest backtest MAE) model.
        forecast: DataFrame with columns month, forecast, lower, upper.
        candidates: Forecast of every candidate (rows: future months, columns: models).
        scores: Backtest accuracy table.
        backtest: Long-format backtest detail.
        history: Monthly series used for fitting.
        notes: Plain-language diagnostics and caveats.
    """

    model_name: str
    forecast: pd.DataFrame
    candidates: pd.DataFrame
    scores: pd.DataFrame
    backtest: pd.DataFrame
    history: pd.Series
    notes: list[str] = field(default_factory=list)


def _diagnostic_notes(
    history: pd.Series,
    best: str,
    scores: pd.DataFrame,
    candidates: pd.DataFrame,
    dropped_partial: bool,
) -> list[str]:
    """Create plain-language caveats about forecast reliability."""
    notes: list[str] = []
    if dropped_partial:
        notes.append("The final month was incomplete and was excluded from fitting.")
    if len(history) >= 15:
        recent = float(history.iloc[-3:].mean())
        baseline = float(history.iloc[-15:-3].mean())
        if baseline > 0 and recent < 0.7 * baseline:
            notes.append(
                f"Net revenue over the last 3 months is {1 - recent / baseline:.0%} below the prior "
                "12-month average. This looks like a structural break, so historical seasonality "
                "may not apply; confirm whether the drop is real or a data-extraction gap."
            )
    if best == NAIVE_MODEL:
        notes.append(
            "No statistical model beat the flat run-rate benchmark in backtesting, so the "
            "forecast assumes the latest month's level holds."
        )
    totals = candidates.sum()
    if len(totals) > 1 and totals.min() > 0 and totals.max() / totals.min() > 2:
        notes.append(
            f"Candidate models disagree widely: 3-month totals range from {totals.min():,.0f} "
            f"to {totals.max():,.0f}. Treat any single number with caution."
        )
    best_row = scores[scores["model"] == best].iloc[0]
    notes.append(
        f"Backtest MAE of the selected model is {best_row['mae']:,.0f} per month "
        f"({best_row['n_origins']:.0f} rolling origins)."
    )
    if abs(best_row["bias"]) > 0.25 * best_row["mae"]:
        direction = "over-forecast" if best_row["bias"] > 0 else "under-forecast"
        notes.append(
            f"In backtests the selected model systematically {direction} by about "
            f"{abs(best_row['bias']):,.0f} per month on average, so the risk is skewed in that direction."
        )
    return notes


def forecast_series(
    history: pd.Series,
    horizon: int = config.FORECAST_HORIZON,
    min_train_months: int = config.FORECAST_MIN_TRAIN_MONTHS,
    level: float = config.FORECAST_INTERVAL_LEVEL,
    models: Sequence[str] | None = None,
    dropped_partial: bool = False,
) -> ForecastResult:
    """Forecast the next ``horizon`` months from a prepared monthly series.

    Use this directly when the series needs custom preparation, e.g. a filtered
    segment that must span the same month range as the full dataset (with zeros
    for months without orders).

    Args:
        history: Continuous month-start series of net revenue (freq ``MS``).
        horizon: Months to forecast.
        min_train_months: First backtest training window size.
        level: Prediction-interval coverage.
        models: Optional subset of candidate names (naive benchmark always included).
        dropped_partial: Whether an incomplete final month was already removed
            (only used for the diagnostic notes).

    Returns:
        A :class:`ForecastResult`.

    Raises:
        ValueError: If the history is too short or no model could be evaluated.
    """
    specs = get_model_specs(models)
    logger.info(
        "Forecasting %d months from %d months of history (%s to %s) with %d candidates",
        horizon,
        len(history),
        history.index[0].strftime("%Y-%m"),
        history.index[-1].strftime("%Y-%m"),
        len(specs),
    )

    backtest = rolling_origin_backtest(history, specs, horizon, min_train_months)
    if backtest.empty:
        raise ValueError("No model could be evaluated in the backtest.")
    scores = score_backtest(backtest)
    best = select_best_model(scores)
    logger.info("Selected model: %s (backtest MAE %.0f)", best, scores.iloc[0]["mae"])

    eligible = set(scores["model"])
    cand: dict[str, pd.Series] = {}
    for spec in specs:
        if spec.name not in eligible or len(history) < spec.min_obs:
            continue
        try:
            cand[spec.name] = forecast_next(history, spec, horizon)
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            logger.warning("Candidate %s could not be fit on full history: %s", spec.name, exc)
    candidates = pd.DataFrame(cand)
    candidates.index.name = "month"

    widths = interval_half_widths(backtest, best, horizon, level).to_numpy()
    point = candidates[best]
    base = point.to_numpy() + 1.0
    forecast = pd.DataFrame(
        {
            "month": point.index,
            "forecast": point.to_numpy(),
            "lower": np.clip(base * np.exp(-widths) - 1.0, 0.0, None),
            "upper": base * np.exp(widths) - 1.0,
        }
    )

    notes = _diagnostic_notes(history, best, scores, candidates, dropped_partial)
    num_cols = ["forecast", "lower", "upper"]
    forecast[num_cols] = forecast[num_cols].round(2)
    return ForecastResult(best, forecast, candidates.round(2), scores, backtest, history, notes)




def run_forecast(
    sales_df: pd.DataFrame,
    horizon: int = config.FORECAST_HORIZON,
    min_train_months: int = config.FORECAST_MIN_TRAIN_MONTHS,
    level: float = config.FORECAST_INTERVAL_LEVEL,
    models: Sequence[str] | None = None,
    drop_incomplete_last_month: bool = True,
) -> ForecastResult:
    """Forecast monthly net revenue for the next ``horizon`` months.

    Args:
        sales_df: Cleaned sales rows (quantity > 0).
        horizon: Months to forecast.
        min_train_months: First backtest training window size.
        level: Prediction-interval coverage.
        models: Optional subset of candidate names (naive benchmark always included).
        drop_incomplete_last_month: Exclude a partial final month from fitting.

    Returns:
        A :class:`ForecastResult`.

    Raises:
        ValueError: If the history is too short or no model could be evaluated.
    """
    history = build_monthly_series(sales_df, drop_incomplete_last_month=drop_incomplete_last_month)
    dropped_partial = drop_incomplete_last_month and not is_last_month_complete(sales_df)
    return forecast_series(history, horizon, min_train_months, level, models, dropped_partial)


def save_forecast(
    result: ForecastResult,
    forecast_path: Path = config.FORECAST_PATH,
    backtest_path: Path = config.BACKTEST_PATH,
) -> None:
    """Persist the forecast (with candidate forecasts) and backtest detail.

    Args:
        result: Output of :func:`run_forecast`.
        forecast_path: Destination for the forecast CSV.
        backtest_path: Destination for the backtest CSV.
    """
    forecast_path.parent.mkdir(parents=True, exist_ok=True)
    out = result.forecast.assign(model=result.model_name).merge(
        result.candidates.add_prefix("candidate_").reset_index(), on="month", how="left"
    )
    out.to_csv(forecast_path, index=False)
    result.backtest.to_csv(backtest_path, index=False)
    logger.info("Saved forecast -> %s and backtest -> %s", forecast_path, backtest_path)


if __name__ == "__main__":
    config.setup_logging()
    sales, _ = load_clean_data()
    res = run_forecast(sales)
    save_forecast(res)
    logger.info("Backtest scores:\n%s", res.scores.round(3).to_string(index=False))
    logger.info("Forecast (%s):\n%s", res.model_name, res.forecast.to_string(index=False))
    logger.info("Candidate forecasts:\n%s", res.candidates.to_string())
    for note in res.notes:
        logger.info("NOTE: %s", note)
