import numpy as np
import torch

from src.data.views import N_FEATURES
from src.models.multi_view_cnn import MultiViewCNN
from tess_hunt.dip_views import BINS, RIVER_ROWS, VIEWS, dip_features, make_dip_views

PERIOD, EPOCH, DURATION = 3.0, 1.0, 0.15
MIDDLE = BINS // 2


def views_of(odd=0.004, even=0.004, second=0.0, period=PERIOD):
    rng = np.random.default_rng(0)
    time = np.arange(0, 54, 1 / 48)
    number = np.round((time - EPOCH) / PERIOD).astype(int)
    dt = time - EPOCH - number * PERIOD
    flux = 1 + rng.normal(0, 2e-4, time.size)
    flux -= np.where(np.abs(dt) < DURATION / 2, np.where(number % 2 == 1, odd, even), 0)
    flux -= np.where(np.abs(np.abs(dt) - PERIOD / 2) < DURATION / 2, second, 0)
    still = rng.normal(0, 1e-3, (2, time.size))
    return make_dip_views(time, flux, *still, np.array([time.size]), period, EPOCH, DURATION)


def middle(dip, name):
    return dip.views[VIEWS.index(name), MIDDLE]


def test_equal_dips_look_equal_and_nothing_else_dips():
    dip = views_of()
    assert dip.views.shape == (len(VIEWS), BINS) and dip.river.shape == (RIVER_ROWS, BINS)
    assert np.isfinite(dip.views).all() and np.isfinite(dip.river).all()
    assert abs(middle(dip, "odd") - middle(dip, "even")) < 0.15
    assert abs(middle(dip, "half_orbit_later")) < 0.2
    assert dip.rows_used == 18


def test_two_stars_show_unequal_dips_and_a_second_dip():
    assert abs(middle(views_of(odd=0.002, even=0.006), "odd") - middle(views_of(odd=0.002, even=0.006), "even")) > 0.5
    dip = views_of(second=0.002)
    assert middle(dip, "half_orbit_later") < -0.3 and middle(dip, "second_dip") < -0.3


def test_period_longer_than_the_data_gives_finite_views():
    dip = views_of(period=80.0)
    assert np.isfinite(dip.views).all() and np.isfinite(dip_features(dip)).all()


def test_network_starts_from_the_kepler_layers():
    kepler, model = MultiViewCNN(with_dips=False), MultiViewCNN()
    model.start_from(kepler)
    assert torch.equal(model.orbit[0].weight, kepler.orbit[0].weight)
    out = model(torch.zeros(2, 1, 400), torch.zeros(2, 1, 201), torch.zeros(2, N_FEATURES), torch.zeros(2, len(VIEWS), BINS),
                torch.zeros(2, 1, RIVER_ROWS, BINS))
    assert out.shape == (2, 2)
