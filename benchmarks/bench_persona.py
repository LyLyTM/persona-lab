"""15 tables for persona-lab. CTRs in percent; MAE in percentage points."""
import sys
from fractions import Fraction as F
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from persona_lab.core import *  # noqa: E402


def t(title):
    print(f"\n== {title} ==")


def r(x, d=4):
    return round(float(x), d)


t("1. Scenario MAE: frozen simulator vs baselines")
for name, (truth, sim) in SCENARIOS.items():
    print(name, "sim", r(mae(truth, sim)), "rule", r(mae(truth, rule_based_pred())),
          "prior0.2", r(mae(truth, direct_prior_pred())),
          "sim/best-base", r(mae(truth, sim) / min(mae(truth, rule_based_pred()),
                                                  mae(truth, direct_prior_pred())), 3))
print("temporal persistence", r(mae(TEMPORAL_TRUTH, DEV_TRUTH)))

t("2. Spearman ordering per scenario")
for name, (truth, sim) in SCENARIOS.items():
    print(name, r(spearman(truth, sim), 3))
print("reverse cue (dev)", r(spearman(DEV_TRUTH, REVERSE_SIM), 3),
      "cross-model (dev)", r(spearman(DEV_TRUTH, GEMINI_SIM), 3))

t("3. Aggregate CTR: truth vs simulator (masking check)")
for name, (truth, sim) in SCENARIOS.items():
    print(name, r(mean(truth.values())), r(mean(sim.values())))

t("4. Oracle global rescale: how much failure is pure scale?")
for name, (truth, sim) in SCENARIOS.items():
    s = oracle_scale(truth, sim)
    print(name, "scale", r(s, 4), "MAE", r(mae(truth, sim)), "->",
          r(mae(truth, scaled(sim, s))))

t("5. Calibration line truth ~ a + b*pred")
for name, (truth, sim) in SCENARIOS.items():
    a, b = calibration_line(truth, sim)
    print(name, "a", r(a), "b", r(b))

t("6. Reverse cue and cross-model on development")
print("frozen MAE", r(mae(DEV_TRUTH, DEV_SIM)),
      "reverse MAE", r(mae(DEV_TRUTH, REVERSE_SIM)),
      "gemini MAE", r(mae(DEV_TRUTH, GEMINI_SIM), 2))

t("7. Paraphrase scale variants (dev MAE, product03 aggregate)")
for i, s in enumerate([F(11, 5), F(27, 20), F(1), F(19, 10), F(23, 20), F(5, 4)], 1):
    print("variant", i, "scale", r(s, 2), "devMAE", r(mae(DEV_TRUTH, scaled(DEV_SIM, s))),
          "p03agg", r(mean(scaled(P03_SIM, s).values())),
          "p03MAE", r(mae(P03_TRUTH, scaled(P03_SIM, s))))

t("8. Caption-term removal diagnostic (product03, scale sweep)")
for s in [F(1), F(2), F(3), F(4), F(5)]:
    print("x", s, "MAE", r(mae(P03_TRUTH, scaled(P03_SIM, s))),
          "prior baseline", r(mae(P03_TRUTH, direct_prior_pred())))

t("9. Cue-strength sweep: MAE by scenario")
for cs in [F(0), F(1, 10), F(1, 5), F(3, 10), F(1, 2), F(4, 5)]:
    p = cue_sim(cs)
    print("cue", r(cs, 2), [r(mae(truth, p)) for truth, _ in SCENARIOS.values()],
          "rho_dev", r(spearman(DEV_TRUTH, p), 3))

t("10. Relevance-gating sweep vs product02 truth")
for g in [F(0), F(1, 2), F(1), F(2), F(4), F(9), F(19)]:
    p = gated_sim(g)
    print("gamma", r(g, 2), "MAE", r(mae(P02_TRUTH, p)),
          "rho", r(spearman(P02_TRUTH, p), 3),
          "parentA", r(p["A"], 3), "nonparentC", r(p["C"], 3))

t("11. Temporal drift sweep: persistence / frozen sim / rule / prior")
for d in [F(0), F(1, 10), F(1, 5), F(2, 5), F(4, 5), F(6, 5)]:
    truth = drift_truth(d)
    print("delta", r(d, 2), [r(mae(truth, x)) for x in
                             (DEV_TRUTH, DEV_SIM, rule_based_pred(),
                              direct_prior_pred())])

t("12. Simulation-noise floor E|K/N-p| (pp), p=0.386%")
for n in [100, 500, 1000, 2000]:
    print("N", n, r(expected_abs_dev(n, F(386, 100000)) * 100, 5),
          "dev MAE for scale", r(mae(DEV_TRUTH, DEV_SIM)))

t("13. Winner's curse: selecting best of K equal configs on dev")
noise = {F(-2, 100): F(1, 4), F(0): F(1, 2), F(2, 100): F(1, 4)}
for k in [1, 2, 3, 6]:
    e_obs, e_true = winners_curse([F(8, 100)] * k, noise)
    print("K", k, "E[reported]", r(e_obs), "E[true]", r(e_true))
errs = [F(8 + i, 100) for i in range(6)]
e_obs, e_true = winners_curse(errs, noise)
print("spread configs 0.08..0.13: E[reported]", r(e_obs), "E[true winner]", r(e_true))

t("14. Permutation masking: perfect aggregate, arbitrary personas")
pm = permutation_masking(DEV_TRUTH)
maes = sorted(m for m, _ in pm)
print("120 perms MAE min/median/max", r(maes[0]), r(maes[60]), r(maes[-1]),
      "share rho<0", sum(1 for _, rho in pm if rho < 0), "/120",
      "rule baseline MAE", r(mae(DEV_TRUTH, rule_based_pred())))

t("15. Persona-level detail, product02 / product03")
for name in ("product02", "product03"):
    truth, sim = SCENARIOS[name]
    for p in PERSONAS:
        print(name, p, "truth", r(truth[p], 3), "sim", r(sim[p], 3),
              "err", r(sim[p] - truth[p], 3))
