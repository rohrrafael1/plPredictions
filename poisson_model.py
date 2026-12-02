"""Time-decayed, regularized independent Poisson football goal model.

Only results strictly before ``cutoff`` are accepted by fit. Team attack and
defence effects are penalized toward a league-average club. Unknown clubs use
that same neutral prior (and are marked in prediction details). The likelihood
assumes independent home and away goal counts; it does not model line-ups,
injuries, red cards, or extra correlation in low-scoring matches.

Probabilities are returned in the fixed order home win, draw, away win. Goal
expectations below are this model's forecasts, not observed shot-based xG.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import poisson


class GoalModel:
    """Poisson team-strength model with an exponential recency weight.

    ``half_life`` is in days. The objective is weighted mean negative log
    likelihood plus ``ridge / 2 * sum(team_effect ** 2)``. The intercept and
    home advantage are unpenalized. The regularization identifies the attack
    and defence effects and shrinks teams with little recent evidence.
    """

    def __init__(self, half_life=365, ridge=0.03):
        if not np.isfinite(half_life) or half_life <= 0:
            raise ValueError("half_life must be a positive finite number")
        if not np.isfinite(ridge) or ridge <= 0:
            raise ValueError("ridge must be a positive finite number")
        self.half_life = float(half_life)
        self.ridge = float(ridge)

    @staticmethod
    def _validate_teams(df):
        for side in ['home', 'away']:
            if not df[side].map(lambda value: isinstance(value, str) and bool(value.strip())).all():
                raise ValueError('Team names must be nonempty strings')
        if (df['home'] == df['away']).any():
            raise ValueError('A team cannot play itself')

    def fit(self, df, cutoff):
        required = {"date", "home", "away", "hg", "ag"}
        if not required.issubset(df.columns):
            raise ValueError(f"Missing columns: {sorted(required - set(df.columns))}")
        if len(df) < 20:
            raise ValueError("At least 20 completed matches are required")
        dates = np.asarray(df["date"], dtype="datetime64[ns]")
        cutoff64 = np.datetime64(cutoff, "ns")
        if np.isnat(cutoff64) or np.isnat(dates).any():
            raise ValueError("Dates and cutoff must be valid")
        if not (dates < cutoff64).all():
            raise ValueError("Every training match must be strictly before cutoff")
        self._validate_teams(df)
        if any(np.asarray(df[side]).dtype.kind == 'b' for side in ['hg', 'ag']):
            raise ValueError('Goals must be counts, not booleans')
        hg = np.asarray(df["hg"], dtype=float)
        ag = np.asarray(df["ag"], dtype=float)
        for goals in (hg, ag):
            if not np.isfinite(goals).all() or (goals < 0).any() or (goals != np.floor(goals)).any():
                raise ValueError("Goals must be finite nonnegative integers")
        teams = sorted(set(df["home"]) | set(df["away"]))
        self.team_index_ = {team: i for i, team in enumerate(teams)}
        n = len(teams)
        hi = np.array([self.team_index_[t] for t in df["home"]], dtype=int)
        ai = np.array([self.team_index_[t] for t in df["away"]], dtype=int)
        age_days = (cutoff64 - dates) / np.timedelta64(1, "D")
        weights = np.exp2(-age_days / self.half_life)
        if not np.isfinite(weights.sum()) or weights.sum() <= 0:
            raise ValueError("Training observations have no usable recency weight")
        weights /= weights.sum()

        def objective(theta):
            attack = theta[2:2 + n]
            defence = theta[2 + n:]
            log_h = theta[0] + theta[1] + attack[hi] + defence[ai]
            log_a = theta[0] + attack[ai] + defence[hi]
            lam_h, lam_a = np.exp(log_h), np.exp(log_a)
            loss = np.dot(weights, lam_h - hg * log_h + lam_a - ag * log_a)
            loss += 0.5 * self.ridge * np.dot(theta[2:], theta[2:])
            rh = weights * (lam_h - hg)
            ra = weights * (lam_a - ag)
            grad = np.empty_like(theta)
            grad[0] = rh.sum() + ra.sum()
            grad[1] = rh.sum()
            grad[2:2 + n] = (np.bincount(hi, weights=rh, minlength=n)
                              + np.bincount(ai, weights=ra, minlength=n)
                              + self.ridge * attack)
            grad[2 + n:] = (np.bincount(ai, weights=rh, minlength=n)
                            + np.bincount(hi, weights=ra, minlength=n)
                            + self.ridge * defence)
            return float(loss), grad

        theta0 = np.zeros(2 + 2 * n)
        away_mean = max(float(np.dot(weights, ag)), 0.1)
        home_mean = max(float(np.dot(weights, hg)), 0.1)
        theta0[0] = np.log(away_mean)
        theta0[1] = np.log(home_mean / away_mean)
        result = minimize(objective, theta0, jac=True, method="L-BFGS-B",
                          bounds=[(-3, 2), (-1.5, 1.5)] + [(-2, 2)] * (2 * n),
                          options={"maxiter": 350, "ftol": 1e-11, "gtol": 1e-7})
        if not result.success:
            raise RuntimeError(f"Poisson fit did not converge: {result.message}")
        self.intercept_ = float(result.x[0])
        self.home_advantage_ = float(result.x[1])
        self.attack_ = result.x[2:2 + n].copy()
        self.defence_ = result.x[2 + n:].copy()
        self.cutoff_ = str(cutoff64.astype("datetime64[D]"))
        self.diagnostics_ = {"converged": True, "iterations": int(result.nit),
                             "training_matches": len(df), "teams": n,
                             "objective": float(result.fun),
                             "weighted_goal_nll": float(result.fun
                                 - 0.5 * self.ridge * np.dot(result.x[2:], result.x[2:])
                                 + np.dot(weights, gammaln(hg + 1) + gammaln(ag + 1)))}
        return self

    def _rates(self, df):
        if not hasattr(self, "team_index_"):
            raise ValueError("Fit the model before predicting")
        if not {"home", "away"}.issubset(df.columns):
            raise ValueError("Prediction rows need home and away columns")
        self._validate_teams(df)
        attack = np.r_[self.attack_, 0.0]
        defence = np.r_[self.defence_, 0.0]
        unknown = len(self.team_index_)
        hi = np.array([self.team_index_.get(t, unknown) for t in df["home"]], dtype=int)
        ai = np.array([self.team_index_.get(t, unknown) for t in df["away"]], dtype=int)
        lam_h = np.exp(self.intercept_ + self.home_advantage_ + attack[hi] + defence[ai])
        lam_a = np.exp(self.intercept_ + attack[ai] + defence[hi])
        return lam_h, lam_a, hi == unknown, ai == unknown

    @staticmethod
    def _score_grid(lam_h, lam_a):
        # Adapt the support to each rate, retaining at least 1 - 2e-13 mass.
        # Renormalization makes every displayed market use the same grid.
        nh = max(12, int(poisson.ppf(1 - 1e-13, lam_h)))
        na = max(12, int(poisson.ppf(1 - 1e-13, lam_a)))
        grid = np.outer(poisson.pmf(np.arange(nh + 1), lam_h),
                        poisson.pmf(np.arange(na + 1), lam_a))
        return grid / grid.sum()

    def predict_proba(self, df):
        lam_h, lam_a, _, _ = self._rates(df)
        probabilities = np.empty((len(df), 3))
        for i, (h, a) in enumerate(zip(lam_h, lam_a)):
            grid = self._score_grid(h, a)
            probabilities[i] = [np.tril(grid, -1).sum(), np.trace(grid),
                                 np.triu(grid, 1).sum()]
        return probabilities

    def predict_details(self, df):
        lam_h, lam_a, unknown_h, unknown_a = self._rates(df)
        details = []
        for h, a, uh, ua in zip(lam_h, lam_a, unknown_h, unknown_a):
            grid = self._score_grid(h, a)
            modal = np.unravel_index(int(grid.argmax()), grid.shape)
            home_goals, away_goals = np.indices(grid.shape)
            details.append({"lambda_home": float(h), "lambda_away": float(a),
                            "score_home": int(modal[0]), "score_away": int(modal[1]),
                            "score_probability": float(grid[modal]),
                            "over_2_5": float(grid[home_goals + away_goals > 2].sum()),
                            "both_score": float(grid[1:, 1:].sum()),
                            "unknown_home": bool(uh), "unknown_away": bool(ua)})
        return details
