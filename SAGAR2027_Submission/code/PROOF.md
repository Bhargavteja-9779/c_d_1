# Coverage property of the correction layer under delayed feedback

This is the statement used in the paper, with its proof. Without delay or a base offset it is Theorem 5.1 of
Ramalingam, Kiyani and Roth (ICML 2025): group-weighted gradient updates, groups in [0, 1], bounded scores. Here a term
for feedback delay is added and it is applied to a clipped base offset. It is not a new result.

## Setting

One tail. At time `i` the residual is `s_i`, the self-tuning calibrator gives a base offset `q~_i`, and the issued
offset is `q_i = clip(q~_i, -M, M) + p_i`, where `p_i = phi_i . c` is computed **at the time of issue**, that is, with
the updates of scored hours at least `h` clock hours old only. The firing strengths `phi_i` are non-negative and sum to one. A miss is
`e_i = 1` if `s_i > q_i`, else `0`. Updates are applied in the order of `i`:

    c_{i+1} = c_i + eta * g_i * phi_i,        g_i = e_i - a,        c_1 = 0.

Here `0 < a < 1`, and `i = 1, 2, ...` numbers the scored hours only; hours without a residual (solar night, missing
data) make no update. There are then still at most `h - 1` numbered hours between the state that issued `p_i` and `c_i`.

## Statement

If `|s_i| <= B` and `eta > 0`, then after `T` updates, for every rule `r` and whatever produced `q~`,

    | sum_{i <= T} phi_{r,i} (e_i - a) |  <=  sqrt( T * (2 eta (B + M) + (2h - 1) eta^2) ) / eta.

## Proof

Let `u_i = s_i - clip(q~_i, -M, M)`. Then `|u_i| <= B + M`, and `e_i = 1` exactly when `u_i > p_i`.

Expanding the square,

    ||c_{i+1}||^2 = ||c_i||^2 + 2 eta g_i (phi_i . c_i) + eta^2 g_i^2 ||phi_i||^2.

Three facts bound the right side.

1. `g_i` lies in `[-a, 1 - a]`, so `|g_i| <= 1`, and `||phi_i|| <= 1` because `phi_i` is on the simplex.
2. The state `c_i` differs from the state that produced `p_i` by at most `h - 1` updates. Each changes `phi_i . c` by
   at most `eta`, so `|phi_i . c_i - p_i| <= (h - 1) eta`.
3. `g_i p_i <= B + M`. After a miss, `p_i < u_i <= B + M` and `g_i = 1 - a > 0`. After a hit, `p_i >= u_i >= -(B + M)`
   and `g_i = -a < 0`.

Hence `||c_{i+1}||^2 <= ||c_i||^2 + 2 eta (B + M) + 2 (h - 1) eta^2 + eta^2`. Summing from `i = 1` to `T`,

    ||c_{T+1}||^2 <= T * (2 eta (B + M) + (2h - 1) eta^2).

Finally `c_{r,T+1} = eta * sum_{i <= T} phi_{r,i} (e_i - a)`, and `|c_{r,T+1}| <= ||c_{T+1}||`. QED.

## What it does and does not say

- It bounds the firing-weighted excess of misses of each rule. Dividing by the rule's total firing
  `n_r = sum_i phi_{r,i}` shows that the rule's firing-weighted miss rate tends to `a` if `n_r` grows faster than
  `sqrt(T)`.
- It is asymptotic. At the sample sizes of the paper the bound certifies no numerical coverage.
- It is proved for the offsets before crossed bounds are replaced by their midpoint and bounds are floored at zero.
  Because load and generation are non-negative (negative readings are set to zero), those two steps never turn a
  covered hour into a miss, so the upper side, `sum phi_{r,i} (e_i - a) <= bound`, also holds for the misses of each
  issued bound. The lower side (not too few misses) need not.
