import numpy as np

from cxe.domain.analog import AnalogConfig, choose_templates, systematic_counts
from cxe.domain.calendar import monthly_to_daily_weights
from cxe.domain.pattern import fit_monthly_pattern, monthly_stat


def test_systematic_counts_sum_and_proportion():
    c = systematic_counts(np.array([1.0, 3.0, 0.0]), 8, 0.5)
    assert c.sum() == 8
    assert c.tolist() == [2, 6, 0]


def test_templates_same_year_then_nearest():
    pool_g = np.array([0.0, 1.0, 2.0, 3.0])
    pool_y = np.array([2015, 2016, 2015, 2050])
    pool_ssp = np.array([True, True, True, False])
    cfg = AnalogConfig(members=4, scale=0.1, same_year_share=1.0, same_year_decay=1e9)
    t = choose_templates(np.array([3.0]), np.array([2015]), pool_g, pool_y, pool_ssp, cfg, np.random.default_rng(0))
    assert sorted(t[0].tolist()) == [0, 0, 2, 2]
    cfg = AnalogConfig(members=4, scale=0.1, same_year_share=0.0, same_year_decay=1.0)
    t = choose_templates(np.array([3.0]), np.array([2015]), pool_g, pool_y, pool_ssp, cfg, np.random.default_rng(0))
    assert set(t[0].tolist()) == {3}


def test_pattern_recovers_linear_trend():
    rng = np.random.default_rng(1)
    years, cells = 40, 3
    g = np.linspace(0, 2, years)
    daily = (280 + 1.5 * g[None, :, None] + rng.normal(0, 0.01, (cells, years, 365))).reshape(cells, -1)
    x = np.column_stack([np.ones(years), g])
    pat = fit_monthly_pattern(monthly_stat(daily, "mean"), x)
    np.testing.assert_allclose(pat.coef[1], 1.5, atol=0.01)


def test_daily_weights_reproduce_constant_and_mid_month():
    w = monthly_to_daily_weights()
    monthly = np.arange(12.0)
    daily = w @ monthly
    assert daily[15] == 0.0  # 16 January is January's centre
    np.testing.assert_allclose(w.sum(axis=1), 1.0)


def test_cellwise_fit_matches_shared_fit_when_designs_equal():
    rng = np.random.default_rng(2)
    stat = rng.normal(size=(4, 30, 12))
    x = np.column_stack([np.ones(30), rng.normal(size=30), rng.normal(size=30)])
    shared = fit_monthly_pattern(stat, x)
    cellwise = fit_monthly_pattern(stat, np.repeat(x[:, None, :], 4, axis=1))
    np.testing.assert_allclose(cellwise.coef, shared.coef, atol=1e-10)
    np.testing.assert_allclose(cellwise.evaluate(np.repeat(x[:, None, :], 4, axis=1)), shared.evaluate(x), atol=1e-10)
