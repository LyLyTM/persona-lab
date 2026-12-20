import unittest
from fractions import Fraction as F

from persona_lab.core import *


class TestScenarios(unittest.TestCase):
    def test_dev_aggregate_matches_paper_table3(self):
        self.assertEqual(mean(DEV_TRUTH.values()), F(3862, 10000))
        self.assertEqual(mean(DEV_SIM.values()), F(3648, 10000))
        # paper's 87.10 overall is impression-weighted; persona mean is 88.2
        self.assertEqual(mean(GEMINI_SIM.values()), F(882, 10))

    def test_dev_spearman_point_six(self):
        self.assertAlmostEqual(float(spearman(DEV_TRUTH, DEV_SIM)), 0.6, places=9)

    def test_temporal_beats_baselines_but_not_persistence(self):
        sim = mae(TEMPORAL_TRUTH, TEMPORAL_SIM)
        self.assertLess(sim, mae(TEMPORAL_TRUTH, rule_based_pred()) / 2)
        self.assertLess(mae(TEMPORAL_TRUTH, DEV_TRUTH), sim)
        self.assertAlmostEqual(float(spearman(TEMPORAL_TRUTH, TEMPORAL_SIM)), 0.8, places=9)

    def test_product02_ordering_ok_calibration_dead(self):
        self.assertGreater(float(spearman(P02_TRUTH, P02_SIM)), 0.97)
        ratio = mae(P02_TRUTH, P02_SIM) / mae(P02_TRUTH, rule_based_pred())
        self.assertGreater(ratio, 16)
        self.assertLess(ratio, 19)

    def test_product03_both_fail(self):
        self.assertAlmostEqual(float(spearman(P03_TRUTH, P03_SIM)), 0.1, places=9)
        self.assertEqual(mean(P03_TRUTH.values()), F(288, 1000))
        self.assertEqual(mean(P03_SIM.values()), F(54, 1000))
        self.assertGreater(mae(P03_TRUTH, P03_SIM),
                           2 * mae(P03_TRUTH, direct_prior_pred()))

    def test_reverse_cue_flips_ordering(self):
        self.assertAlmostEqual(float(spearman(DEV_TRUTH, REVERSE_SIM)), -0.9, places=9)
        self.assertGreater(mae(DEV_TRUTH, REVERSE_SIM), 4 * mae(DEV_TRUTH, DEV_SIM))

    def test_cross_model_scale_catastrophe(self):
        self.assertGreater(mae(DEV_TRUTH, GEMINI_SIM), 1000 * mae(DEV_TRUTH, DEV_SIM))

    def test_oracle_rescale_repairs_most_of_product_failure(self):
        for truth, sim in ((P02_TRUTH, P02_SIM), (P03_TRUTH, P03_SIM)):
            s = oracle_scale(truth, sim)
            self.assertLess(mae(truth, scaled(sim, s)),
                            mae(truth, direct_prior_pred()))

    def test_oracle_scale_is_exact_breakpoint(self):
        s = oracle_scale(P02_TRUTH, P02_SIM)
        self.assertIn(s, [P02_TRUTH[p] / P02_SIM[p] for p in PERSONAS])

    def test_caption_removal_helps_but_still_loses_to_prior(self):
        fixed = mae(P03_TRUTH, scaled(P03_SIM, 3))
        self.assertLess(fixed, mae(P03_TRUTH, P03_SIM) * F(3, 5))
        self.assertGreater(fixed, mae(P03_TRUTH, direct_prior_pred()))

    def test_calibration_slope_collapses_on_product02(self):
        _, b_dev = calibration_line(DEV_TRUTH, DEV_SIM)
        _, b_p02 = calibration_line(P02_TRUTH, P02_SIM)
        self.assertAlmostEqual(float(b_dev), 1.0, delta=0.05)
        self.assertLess(float(b_p02), 0.1)


class TestGenerative(unittest.TestCase):
    def test_cue_strength_optimum_depends_on_scenario(self):
        grid = [F(i, 10) for i in range(9)]
        best_dev = min(grid, key=lambda c: mae(DEV_TRUTH, cue_sim(c)))
        best_p03 = min(grid, key=lambda c: mae(P03_TRUTH, cue_sim(c)))
        self.assertGreater(best_dev, F(3, 10))
        self.assertEqual(best_p03, F(0))

    def test_reverse_cue_sim_mirrors_ordering(self):
        fwd = spearman(DEV_TRUTH, cue_sim(F(3, 10)))
        rev = spearman(DEV_TRUTH, cue_sim(F(3, 10), reverse=True))
        self.assertGreater(float(fwd), 0.8)
        self.assertLess(float(rev), -0.8)

    def test_gating_ordering_saturates_calibration_degrades(self):
        rhos = {round(float(spearman(P02_TRUTH, gated_sim(g))), 6)
                for g in (F(1, 2), F(2), F(19))}
        self.assertEqual(len(rhos), 1)
        self.assertLess(mae(P02_TRUTH, gated_sim(F(1, 2))),
                        mae(P02_TRUTH, gated_sim(F(0))))
        self.assertGreater(mae(P02_TRUTH, gated_sim(F(19))),
                           mae(P02_TRUTH, gated_sim(F(0))))

    def test_drift_crossover_persistence_then_rule(self):
        small = drift_truth(F(1, 10))
        self.assertLess(mae(small, DEV_TRUTH), mae(small, DEV_SIM))
        large = drift_truth(F(4, 5))
        self.assertLess(mae(large, rule_based_pred()), mae(large, DEV_SIM))
        self.assertLess(mae(large, rule_based_pred()), mae(large, DEV_TRUTH))

    def test_paraphrase_scale_nonmonotonic_in_variant(self):
        scales = [F(11, 5), F(27, 20), F(1), F(19, 10), F(23, 20), F(5, 4)]
        maes = [mae(DEV_TRUTH, scaled(DEV_SIM, s)) for s in scales]
        self.assertEqual(min(maes), maes[2])          # frozen variant best
        self.assertGreater(max(maes), 5 * min(maes))  # wording swing huge


class TestExactNoiseSelection(unittest.TestCase):
    def test_binom_pmf_sums_to_one(self):
        self.assertEqual(sum(binom_pmf(50, F(1, 250))), F(1))

    def test_noise_floor_exceeds_dev_mae_at_n1000(self):
        floor_pp = expected_abs_dev(1000, F(386, 100000)) * 100
        self.assertGreater(floor_pp, mae(DEV_TRUTH, DEV_SIM))

    def test_noise_floor_shrinks_like_root_n(self):
        a = float(expected_abs_dev(500, F(386, 100000)))
        b = float(expected_abs_dev(2000, F(386, 100000)))
        self.assertAlmostEqual(a / b, 2.0, delta=0.15)

    def test_winners_curse_exact_equal_configs(self):
        noise = {F(-2, 100): F(1, 4), F(0): F(1, 2), F(2, 100): F(1, 4)}
        e_obs, e_true = winners_curse([F(8, 100)] * 6, noise)
        self.assertEqual(e_true, F(8, 100))
        self.assertLess(e_obs, F(65, 1000))

    def test_winners_curse_grows_with_k(self):
        noise = {F(-2, 100): F(1, 4), F(0): F(1, 2), F(2, 100): F(1, 4)}
        obs = [winners_curse([F(8, 100)] * k, noise)[0] for k in (1, 2, 3, 6)]
        self.assertEqual(obs, sorted(obs, reverse=True))

    def test_selection_picks_worse_true_config_sometimes(self):
        noise = {F(-2, 100): F(1, 4), F(0): F(1, 2), F(2, 100): F(1, 4)}
        errs = [F(8 + i, 100) for i in range(6)]
        e_obs, e_true = winners_curse(errs, noise)
        self.assertGreater(e_true, errs[0])   # winner often not truly best
        self.assertLess(e_obs, e_true)        # reported error optimistic

    def test_permutation_masking(self):
        pm = permutation_masking(DEV_TRUTH)
        self.assertEqual(len(pm), 120)
        maes = sorted(m for m, _ in pm)
        self.assertEqual(maes[0], F(0))
        self.assertGreater(maes[60], mae(DEV_TRUTH, rule_based_pred()) * F(9, 10))
        self.assertEqual(sum(1 for _, r in pm if r < 0), 57)

    def test_ranks_ties_average(self):
        r = ranks(P02_SIM)
        self.assertEqual(r["C"], r["D"])
        self.assertEqual(r["C"], F(9, 2))


if __name__ == "__main__":
    unittest.main()
