"""Per-counterparty toxicity: alpha_hat_j = P(counterparty j is informed).

Every trade is scored at the next reveal against the *public* fair value:

    M = sign * (V_{t+1} - V_t),   sign = +1 if the counterparty bought, -1 if it sold

so M > 0 means the trade went against the market maker. For uninformed flow (noise, momentum)
E[M] = 0 exactly, because V_t is a Doob martingale in the public filtration [Canon: Williams 1991].

Estimator "beta"  [Canon conjugacy, adapted]  Beta(a, b) posterior on rho_j = P(M > 0), ties
                  skipped; alpha_hat = clip((rho_hat - rho_N) / (rho_I - rho_N), 0, 1).
Estimator "sprt"  [Canon: Wald 1945]  log-odds l_j += log f_I(M) / f_N(M); alpha_hat = logistic(l_j).

rho_N, rho_I, f_N and f_I are calibrated offline by simulating trades of each type under the
bot's own edge model (k_model). The informed trader's true k is never used.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Literal

import numpy as np

from card_mm.core_types import Fill
from card_mm.fair_value import STANDARD_DECK, fair_value

# --------------------------------------------------------------------------- calibration


@dataclass(frozen=True, eq=False)
class Calibration:
    rho_N: float            # P(M > 0 | M != 0) for an uninformed trade (0.5 by symmetry)
    rho_I: float            # P(M > 0 | M != 0) for an informed trade
    edges: np.ndarray       # histogram bin edges for M
    llr: np.ndarray         # log f_I(M) / f_N(M) per bin (Laplace-smoothed)
    n_informed: int
    n_noise: int

    def log_lr(self, m: float) -> float:
        i = int(np.clip(np.searchsorted(self.edges, m, side="right") - 1, 0, len(self.llr) - 1))
        return float(self.llr[i])


def _rho(m: np.ndarray) -> float:
    pos, neg = int((m > 0).sum()), int((m < 0).sum())
    return pos / (pos + neg) if pos + neg else 0.5


@lru_cache(maxsize=32)
def calibrate(
    N: int, k_model: int, W: float, n: int = 20_000, seed: int = 12345, bin_width: float = 0.5
) -> Calibration:
    """Simulate markouts of informed and uninformed trades.

    Each sample: deal N cards, pick a round t, and a posted half-spread h ~ Uniform[0, W/2] (so the
    fit covers the range of half-spreads the bot actually posts). The model informed trader knows
    the next k_model cards and trades only if |D| > h; an uninformed trader picks a random side.
    """
    rng = np.random.default_rng(seed)
    deck = np.array(STANDARD_DECK)
    m_inf, m_noise = [], []
    for _ in range(n):
        hidden = rng.permutation(deck)[:N].tolist()
        t = int(rng.integers(0, N))
        v_t = fair_value(hidden[:t], N)
        dv = fair_value(hidden[: t + 1], N) - v_t
        m_noise.append((1 if rng.random() < 0.5 else -1) * dv)

        known = hidden[: t + k_model]
        pool = list(STANDARD_DECK)
        for c in known:
            pool.remove(c)
        posterior = sum(known) + (N - len(known)) * (sum(pool) / len(pool))
        d, h = posterior - v_t, rng.uniform(0, W / 2)
        if d > h:
            m_inf.append(dv)
        elif d < -h:
            m_inf.append(-dv)

    mi, mn = np.array(m_inf), np.array(m_noise)
    lim = math.ceil(max(np.abs(mi).max(), np.abs(mn).max()) / bin_width + 1) * bin_width
    edges = np.arange(-lim, lim + bin_width, bin_width)
    fi = np.histogram(mi, edges)[0] + 1.0   # Laplace smoothing: no bin has zero likelihood
    fn = np.histogram(mn, edges)[0] + 1.0
    llr = np.log(fi / fi.sum()) - np.log(fn / fn.sum())
    return Calibration(_rho(mn), _rho(mi), edges, llr, len(mi), len(mn))


# --------------------------------------------------------------------------- model


@dataclass
class CPStats:
    a: float
    b: float
    log_odds: float
    n_trades: int = 0


@dataclass
class ToxicityModel:
    """Scores every counterparty ID from its markouts. Persists across games (IDs are persistent)."""

    calibration: Calibration
    kind: Literal["beta", "sprt"] = "beta"
    alpha0: float = 0.1          # prior for an unseen counterparty
    prior_strength: float = 4.0  # Beta prior pseudo-trades
    max_log_odds: float = 20.0
    stats: dict[str, CPStats] = field(default_factory=dict)
    pending: list[tuple[str, int, float]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.kind not in ("beta", "sprt"):
            raise ValueError(f"kind must be 'beta' or 'sprt', got {self.kind!r}")

    # -- priors
    def _new_stats(self) -> CPStats:
        c = self.calibration
        rho0 = c.rho_N + self.alpha0 * (c.rho_I - c.rho_N)   # prior mean maps back to alpha0
        a0 = self.prior_strength * rho0
        return CPStats(a=a0, b=self.prior_strength - a0, log_odds=math.log(self.alpha0 / (1 - self.alpha0)))

    # -- queries
    def alpha(self, cp_id: str) -> float:
        st = self.stats.get(cp_id)
        if st is None:
            return self.alpha0
        if self.kind == "sprt":
            return 1.0 / (1.0 + math.exp(-st.log_odds))
        c = self.calibration
        rho_hat = st.a / (st.a + st.b)
        return float(np.clip((rho_hat - c.rho_N) / (c.rho_I - c.rho_N), 0.0, 1.0))

    def mean_alpha(self) -> float:
        """Public protocol: the expected arrival mix, uniform over the IDs seen so far."""
        if not self.stats:
            return self.alpha0
        return float(np.mean([self.alpha(j) for j in self.stats]))

    # -- updates
    def record(self, fill: Fill) -> None:
        """Queue a trade to be scored at the next reveal."""
        sign = 1 if fill.mm_qty < 0 else -1   # MM sold -> the counterparty bought
        self.pending.append((fill.cp_id, sign, fill.fair_at_fill))
        self.stats.setdefault(fill.cp_id, self._new_stats())

    def on_reveal(self, v_new: float) -> None:
        """Score every queued trade against the new public fair value, then clear the queue."""
        for cp_id, sign, v_trade in self.pending:
            m = sign * (v_new - v_trade)
            st = self.stats[cp_id]
            st.n_trades += 1
            if m > 0:
                st.a += 1
            elif m < 0:
                st.b += 1
            st.log_odds = float(np.clip(st.log_odds + self.calibration.log_lr(m),
                                        -self.max_log_odds, self.max_log_odds))
        self.pending.clear()
