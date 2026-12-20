"""Exact laboratory for LLM-persona behavioral validity (arXiv:2612.27857).

Analogue, not a replication: the development-scenario observed/predicted
persona CTRs and the cross-model predictions are the paper's Table 3
values; temporal/product held-out truths and frozen-simulator predictions
are an invented exact-rational analogue consistent with the paper's
narrative (Sections 4-5).  All CTRs are in percent, as Fraction.
"""
from fractions import Fraction
from itertools import permutations
from math import comb, sqrt

F = Fraction
PERSONAS = ("A", "B", "C", "D", "E")
# age midpoint, parent flag (paper Section 3.1)
AGE = {"A": 50, "B": 60, "C": 30, "D": 30, "E": 40}
PARENT = {"A": True, "B": True, "C": False, "D": False, "E": True}

# Paper Table 3 (Product-01 development, CTR %).
DEV_TRUTH = {"A": F(680, 1000), "B": F(608, 1000), "C": F(175, 1000),
             "D": F(201, 1000), "E": F(267, 1000)}
DEV_SIM = {"A": F(492, 1000), "B": F(672, 1000), "C": F(265, 1000),
           "D": F(169, 1000), "E": F(226, 1000)}
GEMINI_SIM = {"A": F(9347, 100), "B": F(8039, 100), "C": F(9085, 100),
              "D": F(7911, 100), "E": F(9718, 100)}

# Analogue held-out scenarios (invented, narrative-consistent).
TEMPORAL_TRUTH = {"A": F(64, 100), "B": F(58, 100), "C": F(19, 100),
                  "D": F(22, 100), "E": F(29, 100)}
TEMPORAL_SIM = {"A": F(50, 100), "B": F(66, 100), "C": F(20, 100),
                "D": F(18, 100), "E": F(27, 100)}
# Product-02 analogue: parents truly highest but < 0.7%; simulator gates
# on parental relevance, predicting ~5% for parents, ~0 for non-parents.
P02_TRUTH = {"A": F(65, 100), "B": F(60, 100), "C": F(30, 100),
             "D": F(32, 100), "E": F(45, 100)}
P02_SIM = {"A": F(49, 10), "B": F(46, 10), "C": F(2, 100),
           "D": F(2, 100), "E": F(38, 10)}
# Product-03 analogue: observed aggregate 0.288% (paper), frozen simulator
# aggregate 0.054% (paper Table 2), Spearman 0.1 by construction.
P03_TRUTH = {"A": F(28, 100), "B": F(24, 100), "C": F(33, 100),
             "D": F(30, 100), "E": F(29, 100)}
P03_SIM = {"A": F(65, 1000), "B": F(30, 1000), "C": F(45, 1000),
           "D": F(55, 1000), "E": F(75, 1000)}
# Reverse-cue analogue on Product-01: Spearman -0.9 by construction.
REVERSE_SIM = {"A": F(18, 100), "B": F(15, 100), "C": F(55, 100),
               "D": F(50, 100), "E": F(30, 100)}

SCENARIOS = {
    "dev": (DEV_TRUTH, DEV_SIM),
    "temporal": (TEMPORAL_TRUTH, TEMPORAL_SIM),
    "product02": (P02_TRUTH, P02_SIM),
    "product03": (P03_TRUTH, P03_SIM),
}


def mean(xs):
    xs = list(xs)
    return sum(xs, F(0)) / len(xs)


def mae(truth, pred):
    return mean(abs(truth[p] - pred[p]) for p in PERSONAS)


def mape(truth, pred):
    return mean(abs(truth[p] - pred[p]) / truth[p] for p in PERSONAS)


def rmse(truth, pred):
    return sqrt(float(mean((truth[p] - pred[p]) ** 2 for p in PERSONAS)))


def ranks(values):
    """Average ranks (1 = largest), exact Fraction."""
    order = sorted(PERSONAS, key=lambda p: -values[p])
    out, i = {}, 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = F(i + j + 2, 2)
        for k in range(i, j + 1):
            out[order[k]] = avg
        i = j + 1
    return out


def spearman(truth, pred):
    """Exact Spearman via Pearson on average ranks (Fraction, may need sqrt)."""
    rt, rp = ranks(truth), ranks(pred)
    mt, mp = mean(rt.values()), mean(rp.values())
    cov = sum((rt[p] - mt) * (rp[p] - mp) for p in PERSONAS)
    vt = sum((rt[p] - mt) ** 2 for p in PERSONAS)
    vp = sum((rp[p] - mp) ** 2 for p in PERSONAS)
    if vt == 0 or vp == 0:
        return F(0)
    val = cov / F(sqrt(float(vt * vp))).limit_denominator(10 ** 12)
    return val


def const_pred(c):
    return {p: c for p in PERSONAS}


def rule_based_pred():
    """Average-CTR rule baseline: development mean for everyone."""
    return const_pred(mean(DEV_TRUTH.values()))


def direct_prior_pred():
    return const_pred(F(2, 10))  # 0.2% (paper Table 1)


def scaled(pred, factor):
    return {p: pred[p] * factor for p in PERSONAS}


def oracle_scale(truth, pred):
    """Best nonnegative global rescale under MAE: weighted median of ratios.

    MAE(s) = mean |t_p - s q_p| is piecewise linear in s with breakpoints
    t_p/q_p; the exact minimum is at a breakpoint (or s=0)."""
    cands = [F(0)] + [truth[p] / pred[p] for p in PERSONAS if pred[p] > 0]
    return min(cands, key=lambda s: mae(truth, scaled(pred, s)))


def calibration_line(truth, pred):
    """Exact least-squares truth ~ a + b*pred."""
    x = [pred[p] for p in PERSONAS]
    y = [truth[p] for p in PERSONAS]
    mx, my = mean(x), mean(y)
    b = sum((x[i] - mx) * (y[i] - my) for i in range(5)) / \
        sum((x[i] - mx) ** 2 for i in range(5))
    return my - b * mx, b


# --- generative analogue for sweeps -------------------------------------
def cue_sim(cue_strength, base=F(36, 100), reverse=False):
    """Simulator whose only structure is the banner-blindness age cue:
    predicted CTR grows with age at rate cue_strength (per decade),
    normalised so the population mean equals base."""
    sign = -1 if reverse else 1
    raw = {p: 1 + sign * cue_strength * F(AGE[p] - 40, 10) for p in PERSONAS}
    m = mean(raw.values())
    return {p: base * raw[p] / m for p in PERSONAS}


def gated_sim(gamma, base=F(40, 100)):
    """Relevance gating: parents get factor (1+gamma), non-parents
    1/(1+gamma), mean-normalised to base. gamma=0 is no gating."""
    raw = {p: (1 + gamma) if PARENT[p] else 1 / (1 + gamma)
           for p in PERSONAS}
    m = mean(raw.values())
    return {p: base * raw[p] / m for p in PERSONAS}


def drift_truth(delta):
    """Temporal drift: each persona's true CTR moves by delta * w_p with
    fixed exact weights w (mixed signs), floored at 0.05%."""
    w = {"A": F(-2, 5), "B": F(-3, 10), "C": F(1, 10), "D": F(1, 5),
         "E": F(1, 4)}
    return {p: max(F(5, 100), DEV_TRUTH[p] + delta * w[p]) for p in PERSONAS}


# --- exact noise / selection --------------------------------------------
def binom_pmf(n, p):
    return [F(comb(n, k)) * p ** k * (1 - p) ** (n - k) for k in range(n + 1)]


def expected_abs_dev(n, p):
    """E|K/n - p| for K~Bin(n,p), exact Fraction."""
    pmf = binom_pmf(n, p)
    return sum(pmf[k] * abs(F(k, n) - p) for k in range(n + 1))


def winners_curse(true_errors, noise):
    """Exact selection bias: K configs, observed error = true + noise,
    noise iid over a finite exact distribution {value: prob}.  Enumerate
    all noise combinations; return (E[observed error of winner],
    E[true error of winner])."""
    K = len(true_errors)
    items = list(noise.items())
    e_obs, e_true = F(0), F(0)
    # iterate product of noise outcomes via recursion
    def rec(i, chosen, prob):
        nonlocal e_obs, e_true
        if i == K:
            obs = [true_errors[j] + chosen[j] for j in range(K)]
            w = min(range(K), key=lambda j: obs[j])
            e_obs += prob * obs[w]
            e_true += prob * true_errors[w]
            return
        for val, pr in items:
            rec(i + 1, chosen + [val], prob * pr)
    rec(0, [], F(1))
    return e_obs, e_true


def permutation_masking(truth):
    """All 120 permutations of the truth as predictions: same aggregate
    CTR, wildly different MAE/Spearman. Returns list of (mae, spearman)."""
    vals = [truth[p] for p in PERSONAS]
    out = []
    for perm in permutations(vals):
        pred = dict(zip(PERSONAS, perm))
        out.append((mae(truth, pred), spearman(truth, pred)))
    return out
