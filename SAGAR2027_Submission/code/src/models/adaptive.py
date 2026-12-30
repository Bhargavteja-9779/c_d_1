"""Self-tuning online calibrators (v2). Same contract as calibrators.py: q[t] uses scores <= t-h only.

The system output is q(t) = sum_r phi_r(t) * f_r(x(t)), a Takagi-Sugeno system with firing strengths phi
(n x R) and consequent inputs x (n x p): p = 1 gives zero-order rules, x = [1, z1, z2] first-order rules,
and R = 1 removes the rules.
"""
import numpy as np

from .calibrators import _finite, _online, _quantile_sorted

EXPERT_ETAS = (0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4)


def _setup(s, a, start, x):
    v = np.sort(_finite(s, start))
    q0, sd = _quantile_sorted(v, 1 - a), v.std()
    base = np.zeros(x.shape[1])
    base[0] = 1.0                       # x[:, 0] must be the constant 1
    return q0 * base, sd


def agg_tracker(s, a, start, h, phi, x, beta, share, local=True, etas=EXPERT_ETAS):
    """Experts with different step sizes, mixed by exponential weights on the pinball loss with fixed share.

    local=True keeps separate expert weights for every rule (weighted by its firing strength);
    local=False keeps one set of weights for the whole system (DtACI-style aggregation)."""
    n, R, K = len(s), phi.shape[1], len(etas)
    init, sd = _setup(s, a, start, x)
    step = np.asarray(etas) * sd
    theta = np.tile(init, (K, R, 1))                       # K experts x R rules x p
    wphi = phi if local else np.ones((n, 1))
    logw = np.zeros((wphi.shape[1], K))
    expert_q = np.full((n, K), np.nan)

    def weights():
        w = np.exp(logw - logw.max(axis=1, keepdims=True))
        return w / w.sum(axis=1, keepdims=True)

    def issue(t):
        out = theta @ x[t]                                 # K x R rule outputs
        expert_q[t] = out @ phi[t]
        w = weights()
        if local:
            return float(phi[t] @ (w * out.T).sum(axis=1))
        return float(w[0] @ expert_q[t])

    def observe(i, q):
        if i < start or np.isnan(s[i]):
            return
        u = s[i] - expert_q[i]
        g = (u > 0).astype(float) - a
        theta[:] += (step * g)[:, None, None] * np.outer(phi[i], x[i])[None]
        loss = np.where(u > 0, (1 - a) * u, -a * u) / sd
        logw[:] -= beta * np.outer(wphi[i], loss)
        w = weights()
        mix = share * wphi[i][:, None]
        w = (1 - mix) * w + mix / K
        logw[:] = np.log(w)

    return _online(n, start, h, issue, observe)


def imbalance_tracker(s, a, start, h, phi, x, eta0, kappa, lam, cap=10.0):
    """Each rule enlarges its step when its recent misses are one-sided."""
    n, R = len(s), phi.shape[1]
    init, sd = _setup(s, a, start, x)
    theta = np.tile(init, (R, 1))
    bias = np.zeros(R)

    def observe(i, q):
        if i < start or np.isnan(s[i]):
            return
        g = float(s[i] > q[i]) - a
        bias[:] += lam * phi[i] * (g - bias)
        mult = np.minimum(1 + kappa * np.abs(bias) / a, cap)
        theta[:] += (eta0 * sd * g * mult * phi[i])[:, None] * x[i][None]

    return _online(n, start, h, lambda t: float(phi[t] @ (theta @ x[t])), observe)


def betting_tracker(s, a, start, h, phi, nodes=801, interleave=True):
    """Parameter-free group-conditional tracker by universal-portfolio betting, after Bharti et al. (2026).

    Our adaptation (not their code): groups are an intercept plus the fuzzy rules, the radius is offset by the
    initialisation quantile and scaled by the initialisation s.d.

    Delayed feedback: betting assumes each outcome arrives before the next bet. With interleave=True, h
    independent copies each handle every h-th hour, so each copy sees its own feedback immediately.
    interleave=False keeps one pooled copy, which can diverge when h > 1."""
    n = len(s)
    c = np.hstack([np.ones((n, 1)), phi])
    J = c.shape[1]
    x = np.ones((n, 1))
    init, sd = _setup(s, a, start, x)
    lam = 0.5 * (1 + np.cos((2 * np.arange(1, nodes + 1) - 1) * np.pi / (2 * nodes)))  # Jeffreys prior nodes
    bet = (lam - a) / (a * (1 - a))
    copies = h if interleave else 1
    logW = np.zeros((copies, J, nodes))

    def theta(k):
        return (np.exp(np.minimum(logW[k], 60)) @ bet) / (nodes * J)

    def observe(i, q):
        if i < start or np.isnan(s[i]):
            return
        g = float(s[i] > q[i]) - a
        logW[i % copies] += np.log1p(np.maximum(np.outer(c[i], bet * g), -1 + 1e-12))

    return _online(n, start, h, lambda t: float(init[0] + sd * (theta(t % copies) @ c[t])), observe)


def corrected_tracker(s, a, start, h, phi, q_base, eta, bound):
    """Fuzzy correction layer (v3): q = clip(q_base) + sum_r phi_r c_r, with c learned by pinball-gradient steps.

    q_base is any causal offset sequence. Clipping it to [-bound, bound] makes the remaining score
    s - q_base bounded, so the rule-wise long-run coverage statement holds for the FINAL offset whatever
    produced q_base. eta = 0 returns the clipped base unchanged."""
    n, R = len(s), phi.shape[1]
    qb = np.clip(np.nan_to_num(q_base), -bound, bound)
    step = eta * np.sort(_finite(s, start)).std()
    c = np.zeros(R)

    def observe(i, q):
        if i < start or np.isnan(s[i]):
            return
        c[:] += step * (float(s[i] > qb[i] + q[i]) - a) * phi[i]

    out = _online(n, start, h, lambda t: float(phi[t] @ c), observe)
    return qb + out
