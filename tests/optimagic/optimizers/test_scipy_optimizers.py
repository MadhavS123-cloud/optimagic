import numpy as np
import pytest
from numpy.testing import assert_array_almost_equal as aaae

import optimagic as om
from optimagic.exceptions import IncompleteBoundsError


def test_differential_evolution_respects_equality_constraint():
    # The constraint is not binding if it is treated as x[0] + x[1] >= -1.
    res = om.minimize(
        fun=lambda x: x @ x,
        params=np.array([1.0, 2.0]),
        algorithm=om.algos.scipy_differential_evolution(seed=0),
        bounds=om.Bounds(lower=np.full(2, -5.0), upper=np.full(2, 5.0)),
        constraints=om.NonlinearConstraint(func=lambda x: x[0] + x[1], value=-1.0),
    )
    aaae(res.params, np.array([-0.5, -0.5]), decimal=4)
    assert res.history is not None
    assert len(res.history.fun) == res.n_fun_evals
    np.testing.assert_allclose(res.history.fun, [x @ x for x in res.history.params])


def test_shgo_without_bounds_raises():
    with pytest.raises(IncompleteBoundsError):
        om.minimize(
            fun=lambda x: x @ x,
            params=np.array([1.0, 2.0]),
            algorithm="scipy_shgo",
        )


@pytest.mark.parametrize("n_cores", [1, 2])
@pytest.mark.parametrize("polish", [False, True])
def test_differential_evolution_collects_history(n_cores, polish):
    result = om.minimize(
        fun=lambda x: x @ x,
        params=np.array([1.0, 2.0]),
        algorithm=om.algos.scipy_differential_evolution(
            seed=0,
            n_cores=n_cores,
            stopping_maxiter=3,
            population_size_multiplier=5,
            polish=polish,
        ),
        bounds=om.Bounds(lower=np.full(2, -5.0), upper=np.full(2, 5.0)),
    )
    history = result.history
    assert history is not None
    assert len(history.fun) == result.n_fun_evals
    np.testing.assert_allclose(history.fun, [x @ x for x in history.params])
    assert len(om.criterion_plot(result).data) > 0


@pytest.mark.parametrize("n_cores", [1, 2])
def test_brute_collects_history(n_cores):
    result = om.minimize(
        fun=lambda x: x @ x,
        params=np.array([1.0, 2.0]),
        algorithm=om.algos.scipy_brute(n_cores=n_cores, n_grid_points=5),
        bounds=om.Bounds(lower=np.full(2, -5.0), upper=np.full(2, 5.0)),
    )
    history = result.history
    assert history is not None
    assert len(history.fun) == 25
    np.testing.assert_allclose(history.fun, [x @ x for x in history.params])
    assert len(om.criterion_plot(result).data) > 0


@pytest.mark.parametrize(
    ("algorithm", "options"),
    [
        ("scipy_brute", {"n_grid_points": 5}),
        (
            "scipy_differential_evolution",
            {"seed": 0, "stopping_maxiter": 3, "polish": False},
        ),
    ],
)
def test_scipy_global_history_uses_custom_batch_evaluator(algorithm, options):
    batch_lengths = []

    def custom_batch_evaluator(func, arguments, *, n_cores, **kwargs):
        assert n_cores == 2
        batch_lengths.append(len(arguments))
        return [func(x) for x in arguments]

    result = om.minimize(
        fun=lambda x: x @ x,
        params=np.array([1.0, 2.0]),
        algorithm=algorithm,
        algo_options={
            **options,
            "n_cores": 2,
            "batch_evaluator": custom_batch_evaluator,
        },
        bounds=om.Bounds(lower=np.full(2, -5.0), upper=np.full(2, 5.0)),
    )
    assert result.history is not None
    assert sum(batch_lengths) == len(result.history.fun)


@pytest.mark.parametrize(
    ("algorithm", "options"),
    [
        ("scipy_brute", {"n_grid_points": 3}),
        (
            "scipy_differential_evolution",
            {"seed": 0, "stopping_maxiter": 3, "polish": False},
        ),
    ],
)
def test_scipy_global_run_benchmark(algorithm, options):
    problems = om.get_benchmark_problems("example")
    name = "helical_valley_good_start"
    problems[name]["inputs"]["bounds"] = om.Bounds(
        lower=np.full(3, -5.0), upper=np.full(3, 5.0)
    )
    results = om.run_benchmark(
        problems={name: problems[name]},
        optimize_options={
            algorithm: {
                "algorithm": algorithm,
                "algo_options": {"n_cores": 2, **options},
            }
        },
        max_criterion_evaluations=3,
        error_handling="raise",
    )
    result = results[name, algorithm]
    assert len(result["criterion_history"]) > 0
    assert len(result["criterion_history"]) == len(result["params_history"])


def test_brute_collects_polishing_history():
    from scipy.optimize import fmin

    target = np.array([0.25, -0.75])
    result = om.minimize(
        fun=lambda x: np.sum((x - target) ** 2),
        params=np.array([1.0, 2.0]),
        algorithm=om.algos.scipy_brute(
            n_cores=2, n_grid_points=5, polishing_function=fmin
        ),
        bounds=om.Bounds(lower=np.full(2, -5.0), upper=np.full(2, 5.0)),
    )
    history = result.history
    assert history is not None
    assert len(history.fun) > 25
    np.testing.assert_allclose(
        history.fun, [np.sum((x - target) ** 2) for x in history.params]
    )
    np.testing.assert_allclose(result.params, target, atol=1e-4)
