"""Paired melanoma-screening metrics on fixed evaluation cases."""

import numpy as np
import pandas as pd

FLAGGED = "Flagged"
BELOW_CUTOFF = "Below cutoff"
NO_RESULT = "No result"
DECISIONS = (FLAGGED, BELOW_CUTOFF, NO_RESULT)


def screening_decisions(scores: np.ndarray, cutoff: float) -> np.ndarray:
    """Keep missing scores separate from explicit decisions below cutoff."""
    return np.select([~np.isfinite(scores), scores >= cutoff], [NO_RESULT, FLAGGED], default=BELOW_CUTOFF)


def screen_counts(outcomes: np.ndarray, melanoma: np.ndarray) -> dict[str, int | float]:
    flagged = outcomes == FLAGGED
    missing = outcomes == NO_RESULT
    caught = int((flagged & melanoma).sum())
    false_alarms = int((flagged & ~melanoma).sum())
    return {
        "Melanomas flagged": caught,
        "Sensitivity": caught / int(melanoma.sum()),
        "False alarms": false_alarms,
        "False-alarm rate": false_alarms / int((~melanoma).sum()),
        "No result": int(missing.sum()),
        "Melanomas with no result": int((missing & melanoma).sum()),
    }


def paired_rate_intervals(cases: pd.DataFrame, *, repetitions: int = 5000, seed: int = 42) -> pd.DataFrame:
    """Bootstrap candidate-minus-baseline rate changes by known case group."""
    melanoma = cases["diagnosis_code"].eq("MEL")
    alarm_change = cases["candidate"].eq(FLAGGED).astype(int) - cases["baseline"].eq(FLAGGED).astype(int)
    missing_change = cases["candidate"].eq(NO_RESULT).astype(int) - cases["baseline"].eq(NO_RESULT).astype(int)
    counts = pd.DataFrame(
        {
            "melanomas": melanoma,
            "non_melanomas": ~melanoma,
            "cases": 1,
            "sensitivity_delta": alarm_change * melanoma,
            "false_alarm_delta": alarm_change * ~melanoma,
            "missing_delta": missing_change,
        }
    )
    grouped = counts.groupby(cases["group_id"], sort=True).sum().to_numpy(dtype=np.int64)
    size = len(grouped)
    generator = np.random.default_rng(seed)
    replicates = generator.multinomial(size, np.full(size, 1 / size), size=repetitions) @ grouped
    observed = grouped.sum(axis=0)

    def changes(totals: np.ndarray) -> np.ndarray:
        denominators = totals[..., :3]
        numerators = totals[..., 3:]
        return np.divide(100.0 * numerators, denominators, out=np.full(numerators.shape, np.nan), where=denominators > 0)

    bounds = np.nanpercentile(changes(replicates), [2.5, 97.5], axis=0)
    observed_changes = [alarm_change[melanoma].ne(0).any(), alarm_change[~melanoma].ne(0).any(), missing_change.ne(0).any()]
    # Resampling identical paired decisions cannot estimate unseen disagreements.
    bounds[:, ~np.asarray(observed_changes)] = np.nan
    return pd.DataFrame(
        {"Change (pp)": changes(observed), "95% CI lower": bounds[0], "95% CI upper": bounds[1]},
        index=["Melanoma sensitivity", "Non-melanoma false-alarm rate", "No-result rate"],
    )
