"""Test the `pypesto.store` module."""

import datetime
import json
import os
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import pytest
import scipy.optimize as so

import pypesto
import pypesto.optimize as optimize
import pypesto.profile as profile
import pypesto.sample as sample
import pypesto.store.auto as auto
from pypesto.C import (
    EXITFLAG,
    FVAL,
    FVAL0,
    GRAD,
    HESS,
    ID,
    MESSAGE,
    N_FVAL,
    N_GRAD,
    N_HESS,
    N_RES,
    N_SRES,
    OPTIMIZATION,
    PROBLEM,
    PROFILING,
    RES,
    SAMPLING,
    SRES,
    X0,
    X,
)
from pypesto.optimize import optimization_result_from_history
from pypesto.store import (
    OptimizationResultHDF5Reader,
    OptimizationResultHDF5Writer,
    ProblemHDF5Reader,
    ProblemHDF5Writer,
    ProfileResultHDF5Reader,
    ProfileResultHDF5Writer,
    SamplingResultHDF5Reader,
    SamplingResultHDF5Writer,
    load_objective_config,
    read_result,
    write_result,
)
from pypesto.store.hdf5 import read_group, write_group

from ..visualize import (
    create_optimization_result,
    create_petab_problem,
    create_problem,
)


def test_storage_opt_result():
    minimize_result = create_optimization_result()
    with TemporaryDirectory(dir=".") as tmpdirname:
        result_file_name = os.path.join(tmpdirname, "a", "b", "result.h5")
        opt_result_writer = OptimizationResultHDF5Writer(result_file_name)
        opt_result_writer.write(minimize_result)
        opt_result_reader = OptimizationResultHDF5Reader(result_file_name)
        read_result = opt_result_reader.read()
        for i, opt_res in enumerate(minimize_result.optimize_result.list):
            for key in opt_res:
                if isinstance(opt_res[key], np.ndarray):
                    np.testing.assert_array_equal(
                        opt_res[key], read_result.optimize_result[i][key]
                    )
                else:
                    assert opt_res[key] == read_result.optimize_result[i][key]


def test_storage_opt_result_update(hdf5_file):
    minimize_result = create_optimization_result()
    minimize_result_2 = create_optimization_result()

    result_file_name = hdf5_file

    opt_result_writer = OptimizationResultHDF5Writer(result_file_name)
    opt_result_writer.write(minimize_result)
    opt_result_writer.write(minimize_result_2, overwrite=True)
    opt_result_reader = OptimizationResultHDF5Reader(result_file_name)
    read_result = opt_result_reader.read()
    for i, opt_res in enumerate(minimize_result_2.optimize_result.list):
        for key in opt_res:
            if isinstance(opt_res[key], np.ndarray):
                np.testing.assert_array_equal(
                    opt_res[key], read_result.optimize_result[i][key]
                )
            else:
                assert opt_res[key] == read_result.optimize_result[i][key]


def test_write_optimizer_results_incrementally():
    """Test writing optimizer results incrementally to the same file."""
    res = create_optimization_result()
    res1, res2 = res.optimize_result.list[:2]

    with TemporaryDirectory() as tmp_dir:
        result_path = Path(tmp_dir, "result.h5")
        writer = OptimizationResultHDF5Writer(result_path)
        writer.write_optimizer_result(res1)
        writer.write_optimizer_result(res2)
        reader = OptimizationResultHDF5Reader(result_path)
        read_res = reader.read()
        assert len(read_res.optimize_result) == 2

        # overwriting works
        writer.write_optimizer_result(res1, overwrite=True)
        # overwriting attempt fails without overwrite=True
        with pytest.raises(RuntimeError):
            writer.write_optimizer_result(res1)


def test_storage_problem(hdf5_file):
    problem = create_problem()
    problem_writer = ProblemHDF5Writer(hdf5_file)
    problem_writer.write(problem)
    problem_reader = ProblemHDF5Reader(hdf5_file)
    read_problem = problem_reader.read()
    problem_attrs = [
        value
        for name, value in vars(ProblemHDF5Writer).items()
        if not name.startswith("_") and not callable(value)
    ]
    for attr in problem_attrs:
        if isinstance(problem.__dict__[attr], np.ndarray):
            np.testing.assert_array_equal(
                problem.__dict__[attr], read_problem.__dict__[attr]
            )
            assert isinstance(read_problem.__dict__[attr], np.ndarray)
        else:
            assert problem.__dict__[attr] == read_problem.__dict__[attr]
            assert not isinstance(read_problem.__dict__[attr], np.ndarray)


def test_storage_trace(hdf5_file):
    objective1 = pypesto.Objective(
        fun=so.rosen, grad=so.rosen_der, hess=so.rosen_hess
    )
    objective2 = pypesto.Objective(
        fun=so.rosen, grad=so.rosen_der, hess=so.rosen_hess
    )
    dim_full = 10
    lb = -5 * np.ones((dim_full, 1))
    ub = 5 * np.ones((dim_full, 1))
    n_starts = 5
    startpoints = pypesto.startpoint.latin_hypercube(
        n_starts=n_starts, lb=lb, ub=ub
    )
    problem1 = pypesto.Problem(
        objective=objective1, lb=lb, ub=ub, x_guesses=startpoints
    )
    problem2 = pypesto.Problem(
        objective=objective2, lb=lb, ub=ub, x_guesses=startpoints
    )

    optimizer1 = optimize.ScipyOptimizer(options={"maxiter": 10})
    optimizer2 = optimize.ScipyOptimizer(options={"maxiter": 10})

    history_options_hdf5 = pypesto.HistoryOptions(
        trace_record=True, storage_file=hdf5_file
    )
    # optimize with history saved to hdf5
    result_hdf5 = optimize.minimize(
        problem=problem1,
        optimizer=optimizer1,
        n_starts=n_starts,
        history_options=history_options_hdf5,
        progress_bar=False,
    )

    # optimizing with history saved in memory
    history_options_memory = pypesto.HistoryOptions(trace_record=True)
    result_memory = optimize.minimize(
        problem=problem2,
        optimizer=optimizer2,
        n_starts=n_starts,
        history_options=history_options_memory,
        progress_bar=False,
    )

    history_entries = [X, FVAL, GRAD, HESS, RES, SRES]
    assert len(result_hdf5.optimize_result.list) == len(
        result_memory.optimize_result.list
    )
    for mem_res in result_memory.optimize_result.list:
        for hdf_res in result_hdf5.optimize_result.list:
            if mem_res["id"] == hdf_res["id"]:
                for entry in history_entries:
                    hdf5_entry_trace = getattr(
                        hdf_res["history"], f"get_{entry}_trace"
                    )()
                    for iteration in range(len(hdf5_entry_trace)):
                        # comparing nan and None difficult
                        if (
                            hdf5_entry_trace[iteration] is None
                            or np.isnan(hdf5_entry_trace[iteration]).all()
                        ):
                            continue
                        np.testing.assert_array_equal(
                            getattr(
                                mem_res["history"], f"get_{entry}_trace"
                            )()[iteration],
                            hdf5_entry_trace[iteration],
                        )


def test_storage_profiling():
    """
    This test tests the saving and loading of profiles
    into HDF5 through pypesto.store.ProfileResultHDF5Writer
    and pypesto.store.ProfileResultHDF5Reader. Tests all entries
    aside from times and message.
    """
    objective = pypesto.Objective(
        fun=so.rosen, grad=so.rosen_der, hess=so.rosen_hess
    )
    dim_full = 10
    lb = -5 * np.ones((dim_full, 1))
    ub = 5 * np.ones((dim_full, 1))
    n_starts = 5
    startpoints = pypesto.startpoint.latin_hypercube(
        n_starts=n_starts, lb=lb, ub=ub
    )
    problem = pypesto.Problem(
        objective=objective, lb=lb, ub=ub, x_guesses=startpoints
    )

    optimizer = optimize.ScipyOptimizer()

    result_optimization = optimize.minimize(
        problem=problem,
        optimizer=optimizer,
        n_starts=n_starts,
        progress_bar=False,
    )
    profile_original = profile.parameter_profile(
        problem=problem,
        result=result_optimization,
        profile_index=[0],
        optimizer=optimizer,
        progress_bar=False,
    )

    fn = "test_file.hdf5"
    try:
        pypesto_profile_writer = ProfileResultHDF5Writer(fn)
        pypesto_profile_writer.write(profile_original)
        pypesto_profile_reader = ProfileResultHDF5Reader(fn)
        profile_read = pypesto_profile_reader.read()

        for key in profile_original.profile_result.list[0][0].keys():
            if (
                profile_original.profile_result.list[0][0].keys is None
                or key == "time_path"
            ):
                continue
            elif isinstance(
                profile_original.profile_result.list[0][0][key], np.ndarray
            ):
                np.testing.assert_array_equal(
                    profile_original.profile_result.list[0][0][key],
                    profile_read.profile_result.list[0][0][key],
                )
            elif isinstance(
                profile_original.profile_result.list[0][0][key], int
            ):
                assert (
                    profile_original.profile_result.list[0][0][key]
                    == profile_read.profile_result.list[0][0][key]
                )
    finally:
        if os.path.exists(fn):
            os.remove(fn)


def test_storage_profiling_high_profile_index():
    """
    Test for potential lexiographic-ordering bug raised in #1676.

    ProfileResultHDF5Reader.read() may fail with an IndexError when there are
    >= 10 profile runs stored, because HDF5 group keys are iterated in
    lexicographic string order (e.g. "10" before "2").
    """
    objective = pypesto.Objective(
        fun=so.rosen, grad=so.rosen_der, hess=so.rosen_hess
    )
    dim_full = 2
    lb = -5 * np.ones(dim_full)
    ub = 5 * np.ones(dim_full)
    problem = pypesto.Problem(objective=objective, lb=lb, ub=ub)

    optimizer = optimize.ScipyOptimizer()
    result = optimize.minimize(
        problem=problem,
        optimizer=optimizer,
        n_starts=1,
        progress_bar=False,
    )

    result = profile.parameter_profile(
        problem=problem,
        result=result,
        profile_index=[0],
        optimizer=optimizer,
        progress_bar=False,
    )

    # Append copies of the first profile run until there are 11 entries
    # (profile_ids 0-10). Triggers potential lexiographic-ordering bug.
    first_run = result.profile_result.list[0]
    for _ in range(10):
        result.profile_result.list.append(first_run)

    assert len(result.profile_result.list) == 11

    with TemporaryDirectory(dir=".") as tmp_dir:
        fn = os.path.join(tmp_dir, "test_profile_high_index.hdf5")
        writer = ProfileResultHDF5Writer(fn)
        writer.write(result)

        reader = ProfileResultHDF5Reader(fn)
        read_result_obj = reader.read()

        assert len(read_result_obj.profile_result.list) == 11


def test_storage_sampling():
    """
    This test tests the saving and loading of samples
    into HDF5 through pypesto.store.SamplingResultHDF5Writer
    and pypesto.store.SamplingResultHDF5Reader. Tests all entries
    aside from time and message.
    """
    objective = pypesto.Objective(
        fun=so.rosen, grad=so.rosen_der, hess=so.rosen_hess
    )
    dim_full = 10
    lb = -5 * np.ones((dim_full, 1))
    ub = 5 * np.ones((dim_full, 1))
    n_starts = 5
    startpoints = pypesto.startpoint.latin_hypercube(
        n_starts=n_starts, lb=lb, ub=ub
    )
    problem = pypesto.Problem(
        objective=objective, lb=lb, ub=ub, x_guesses=startpoints
    )

    optimizer = optimize.ScipyOptimizer()

    result_optimization = optimize.minimize(
        problem=problem,
        optimizer=optimizer,
        n_starts=n_starts,
        progress_bar=False,
    )
    x_0 = result_optimization.optimize_result[0]["x"]
    sampler = sample.AdaptiveParallelTemperingSampler(
        internal_sampler=sample.AdaptiveMetropolisSampler(),
        options={
            "show_progress": False,
        },
        n_chains=1,
    )
    sample_original = sample.sample(
        problem=problem,
        sampler=sampler,
        n_samples=100,
        x0=[x_0],
    )

    fn = "test_file.hdf5"
    try:
        pypesto_sample_writer = SamplingResultHDF5Writer(fn)
        pypesto_sample_writer.write(sample_original)
        pypesto_sample_reader = SamplingResultHDF5Reader(fn)
        sample_read = pypesto_sample_reader.read()

        for key in sample_original.sample_result.keys():
            if sample_original.sample_result[key] is None or key == "time":
                continue
            elif isinstance(sample_original.sample_result[key], np.ndarray):
                np.testing.assert_array_equal(
                    sample_original.sample_result[key],
                    sample_read.sample_result[key],
                )
            elif isinstance(sample_original.sample_result[key], (float, int)):
                np.testing.assert_almost_equal(
                    sample_original.sample_result[key],
                    sample_read.sample_result[key],
                )
    finally:
        if os.path.exists(fn):
            os.remove(fn)


def test_storage_all():
    """Test `read_result` and `write_result`.

    It currently does not test read/write of the problem as this
    is know to not work completely. Also excludes testing the history
    key of an optimization result.
    """
    objective = pypesto.Objective(
        fun=so.rosen, grad=so.rosen_der, hess=so.rosen_hess
    )
    dim_full = 10
    lb = -5 * np.ones((dim_full, 1))
    ub = 5 * np.ones((dim_full, 1))
    n_starts = 5
    problem = pypesto.Problem(objective=objective, lb=lb, ub=ub)

    optimizer = optimize.ScipyOptimizer()
    # Optimization
    result = optimize.minimize(
        problem=problem,
        optimizer=optimizer,
        n_starts=n_starts,
        progress_bar=False,
    )
    # Profiling
    result = profile.parameter_profile(
        problem=problem,
        result=result,
        profile_index=[0],
        optimizer=optimizer,
        progress_bar=False,
    )
    # Sampling
    sampler = sample.AdaptiveMetropolisSampler(
        options={
            "show_progress": False,
        }
    )
    result = sample.sample(
        problem=problem,
        sampler=sampler,
        n_samples=100,
        result=result,
    )
    # Read and write
    filename = "test_file.hdf5"
    try:
        write_result(result=result, filename=filename)
        result_read = read_result(filename=filename)

        # test optimize
        for i, opt_res in enumerate(result.optimize_result.list):
            for key in opt_res:
                if key == "history":
                    continue
                if isinstance(opt_res[key], np.ndarray):
                    np.testing.assert_array_equal(
                        opt_res[key], result_read.optimize_result[i][key]
                    )
                else:
                    assert opt_res[key] == result_read.optimize_result[i][key]

        # test profile
        for key in result.profile_result.list[0][0].keys():
            if (
                result.profile_result.list[0][0].keys is None
                or key == "time_path"
            ):
                continue
            elif isinstance(result.profile_result.list[0][0][key], np.ndarray):
                np.testing.assert_array_equal(
                    result.profile_result.list[0][0][key],
                    result_read.profile_result.list[0][0][key],
                )
            elif isinstance(result.profile_result.list[0][0][key], int):
                assert (
                    result.profile_result.list[0][0][key]
                    == result_read.profile_result.list[0][0][key]
                )

        # test sample
        for key in result.sample_result.keys():
            if result.sample_result[key] is None or key == "time":
                continue
            elif isinstance(result.sample_result[key], np.ndarray):
                np.testing.assert_array_equal(
                    result.sample_result[key],
                    result_read.sample_result[key],
                )
            elif isinstance(result.sample_result[key], (float, int)):
                np.testing.assert_almost_equal(
                    result.sample_result[key],
                    result_read.sample_result[key],
                )
    finally:
        if os.path.exists(filename):
            os.remove(filename)


def test_storage_objective_config():
    """
    Test storing and loading the configuration
    of the objective function.
    """
    # create a problem with a function objective
    problem_fun = create_problem(2, x_names=["a", "b"])
    # create a problem with amici Objective
    problem_amici = create_petab_problem()
    # put together into aggregated objective
    problem_agg = create_problem(2, x_names=["a", "b"])
    objective_agg = pypesto.objective.AggregatedObjective(
        objectives=[problem_fun.objective, problem_amici.objective]
    )
    problem_agg.objective = objective_agg
    config_fun = problem_fun.objective.get_config()
    config_amici = problem_amici.objective.get_config()
    config_agg = objective_agg.get_config()

    fn = "test_file.hdf5"
    try:
        writer = ProblemHDF5Writer(fn)
        writer.write(problem=problem_fun, overwrite=True)
        config_fun_r = load_objective_config(fn)
        writer.write(problem=problem_amici, overwrite=True)
        config_amici_r = load_objective_config(fn)
        writer.write(problem=problem_agg, overwrite=True)
        config_agg_r = load_objective_config(fn)

        # compare the different configurations
        for key in config_fun:
            assert config_fun[key] == config_fun_r[key]
        for key in config_amici:
            assert config_amici[key] == config_amici_r[key]
        for key in config_agg_r:
            if key == "type":
                assert config_agg[key] == config_agg_r[key]
            else:
                assert len(config_agg_r[key]) == len(config_fun_r) or len(
                    config_agg_r[key]
                ) == len(config_amici_r)

    finally:
        if os.path.exists(fn):
            os.remove(fn)


def test_result_from_hdf5_history(hdf5_file):
    """Test whether we can recover a result from a hdf5 file.

    This means that the result obtained directly via minimize, and the result
    obtained from the history should coincide.

    For this aim, run a simple problem and record the full history, such that
    recovery should be possible.
    """
    problem = create_petab_problem()
    history_options_hdf5 = pypesto.HistoryOptions(
        trace_record=True,
        storage_file=hdf5_file,
    )

    # optimize with history saved to hdf5
    result = optimize.minimize(
        problem=problem,
        n_starts=1,
        history_options=history_options_hdf5,
        progress_bar=False,
        options={"allow_failed_starts": False},
    )

    result_from_hdf5 = optimization_result_from_history(
        filename=hdf5_file, problem=problem
    )

    # Currently 'time' is not loaded.
    arguments = [
        ID,
        X,
        FVAL,
        GRAD,
        HESS,
        RES,
        SRES,
        N_FVAL,
        N_GRAD,
        N_HESS,
        N_RES,
        N_SRES,
        X0,
        FVAL0,
        EXITFLAG,
        MESSAGE,
    ]
    for key in arguments:
        if result.optimize_result[0][key] is None:
            assert result_from_hdf5.optimize_result[0][key] is None, key
        elif isinstance(result.optimize_result[0][key], np.ndarray):
            assert np.allclose(
                result.optimize_result[0][key],
                result_from_hdf5.optimize_result[0][key],
            ), key
        else:
            assert (
                result.optimize_result[0][key]
                == result_from_hdf5.optimize_result[0][key]
            ), key


def test_with_history_non_lazy(hdf5_file, optimized_result_with_history):
    """Test that with_history parameter works correctly in non-lazy mode."""
    # Read with history (default)
    result_with_history = read_result(
        hdf5_file, optimize=True, lazy=False, with_history=True
    )

    # Read without history
    result_without_history = read_result(
        hdf5_file, optimize=True, lazy=False, with_history=False
    )

    # Both should have the same number of optimizer results
    assert len(result_with_history.optimize_result) == len(
        result_without_history.optimize_result
    )

    # Check that with_history=True loads history objects
    for opt_result in result_with_history.optimize_result:
        # History should be loaded (Hdf5History object)
        assert opt_result["history"] is not None
        assert hasattr(opt_result["history"], "get_x_trace")

    # Check that with_history=False does NOT load history
    for opt_result in result_without_history.optimize_result:
        # History should be None when with_history=False
        assert opt_result["history"] is None

    # Other attributes should be the same
    for i in range(len(result_with_history.optimize_result)):
        np.testing.assert_array_equal(
            result_with_history.optimize_result[i]["x"],
            result_without_history.optimize_result[i]["x"],
        )
        assert (
            result_with_history.optimize_result[i]["fval"]
            == result_without_history.optimize_result[i]["fval"]
        )


def test_with_history_lazy(hdf5_file, optimized_result_with_history):
    """Test that with_history parameter works in lazy mode.

    In lazy mode, with_history doesn't prevent loading initially since
    everything is lazy, but it should be passed to LazyOptimizerResult.
    """
    # Read with lazy=True and with_history=True
    result_with_history = read_result(
        hdf5_file, optimize=True, lazy=True, with_history=True
    )

    # Read with lazy=True and with_history=False
    result_without_history = read_result(
        hdf5_file, optimize=True, lazy=True, with_history=False
    )

    # Both should have the same number of optimizer results
    assert len(result_with_history.optimize_result) == len(
        result_without_history.optimize_result
    )

    # Both should be LazyOptimizerResult instances
    from pypesto.result import LazyOptimizerResult

    for opt_result in result_with_history.optimize_result:
        assert isinstance(opt_result, LazyOptimizerResult)

    for opt_result in result_without_history.optimize_result:
        assert isinstance(opt_result, LazyOptimizerResult)

    # Other attributes should still be accessible and equal
    for i in range(len(result_with_history.optimize_result)):
        np.testing.assert_array_equal(
            result_with_history.optimize_result[i]["x"],
            result_without_history.optimize_result[i]["x"],
        )
        assert (
            result_with_history.optimize_result[i]["fval"]
            == result_without_history.optimize_result[i]["fval"]
        )


SECTIONS = {PROBLEM, OPTIMIZATION, PROFILING, SAMPLING}


def _rosen_problem(calls=None):
    def fun(x):
        if calls is not None:
            calls.append(1)
        return so.rosen(x)

    objective = pypesto.Objective(fun=fun, grad=so.rosen_der)
    return pypesto.Problem(objective=objective, lb=-np.ones(2), ub=np.ones(2))


def _run(store_type, problem, result=None, **kwargs):
    if store_type == "optimize":
        return optimize.minimize(
            problem, n_starts=1, progress_bar=False, result=result, **kwargs
        )
    if store_type == "profile":
        return profile.parameter_profile(
            problem,
            result=result,
            optimizer=optimize.ScipyOptimizer(),
            profile_index=[0],
            progress_bar=False,
            **kwargs,
        )
    sampler = sample.AdaptiveMetropolisSampler(
        options={"show_progress": False}
    )
    return sample.sample(problem, 10, sampler=sampler, result=result, **kwargs)


def _keys(filename):
    with h5py.File(filename, "r") as f:
        return set(f.keys())


def _seed(filename, *sections):
    with h5py.File(filename, "a") as f:
        for section in sections:
            f.create_group(section).attrs["marker"] = 1


def test_sections_one_after_another(hdf5_file):
    problem = _rosen_problem()
    result = None
    for store_type in ("optimize", "profile", "sample"):
        result = _run(store_type, problem, result, filename=hdf5_file)
    assert _keys(hdf5_file) == SECTIONS


def test_empty_existing_file(tmp_path):
    """`NamedTemporaryFile(delete=False)` leaves an empty file: usable target."""
    fn = tmp_path / "empty.hdf5"
    fn.touch()
    _run("optimize", _rosen_problem(), filename=str(fn))
    assert _keys(fn) == {PROBLEM, OPTIMIZATION}


@pytest.mark.parametrize("store_type", ["optimize", "profile", "sample"])
def test_existing_section_raises_before_run(hdf5_file, store_type):
    calls = []
    _seed(hdf5_file, *SECTIONS)
    with pytest.raises(RuntimeError, match="already contains"):
        _run(store_type, _rosen_problem(calls), filename=hdf5_file)
    assert calls == []


def test_write_result_sections_and_existing_section(hdf5_file):
    result = _run("optimize", _rosen_problem())
    for store_type in ("optimize", "profile"):
        write_result(result, hdf5_file, **{store_type: True})
    assert _keys(hdf5_file) == {PROBLEM, OPTIMIZATION, PROFILING}
    # a failing call leaves the file untouched
    with pytest.raises(RuntimeError, match=PROFILING):
        write_result(result, hdf5_file, profile=True, sample=True)
    assert _keys(hdf5_file) == {PROBLEM, OPTIMIZATION, PROFILING}


def test_file_opened_once_per_call(hdf5_file, monkeypatch):
    result = _run("optimize", _rosen_problem())
    opened = []
    open_file = h5py.File

    def counting_file(*args, **kwargs):
        opened.append(args)
        return open_file(*args, **kwargs)

    monkeypatch.setattr(h5py, "File", counting_file)
    # fresh file: check_sections returns before opening it
    write_result(result, hdf5_file, optimize=True)
    assert len(opened) == 1
    opened.clear()
    read_result(hdf5_file, optimize=True)
    assert len(opened) == 1


@pytest.mark.parametrize("use_autosave", [False, True])
def test_overwrite_replaces_only_its_section(hdf5_file, use_autosave):
    problem = _rosen_problem()
    result = _run("optimize", problem)
    _seed(hdf5_file, *SECTIONS)
    if use_autosave:
        _run("optimize", problem, result, filename=hdf5_file, overwrite=True)
    else:
        write_result(result, hdf5_file, optimize=True, overwrite=True)
    with h5py.File(hdf5_file, "r") as f:
        assert "marker" not in f[OPTIMIZATION].attrs
        assert all(
            "marker" in f[key].attrs for key in SECTIONS - {OPTIMIZATION}
        )


def test_failure_after_run_falls_back(tmp_path, monkeypatch, caplog):
    monkeypatch.chdir(tmp_path)
    real_write = auto.write_result
    targets = []

    def flaky_write(result, filename, **kwargs):
        targets.append(filename)
        if len(targets) == 1:
            raise OSError("disk full")
        return real_write(result=result, filename=filename, **kwargs)

    monkeypatch.setattr(auto, "write_result", flaky_write)
    result = _run(
        "optimize", _rosen_problem(), filename=str(tmp_path / "f.h5")
    )
    assert result is not None
    assert "disk full" in caplog.text
    assert not (tmp_path / "f.h5").exists()
    assert (tmp_path / targets[1]).exists()


def test_fallback_failure_still_returns_result(tmp_path, monkeypatch, caplog):
    def failing_write(**kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(auto, "write_result", failing_write)
    result = _run(
        "optimize", _rosen_problem(), filename=str(tmp_path / "f.h5")
    )
    assert len(result.optimize_result) == 1
    assert "only kept in memory" in caplog.text


def test_default_filename_format(monkeypatch):
    class FixedDatetime(datetime.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 1, 31, 12, 34, 56)

    monkeypatch.setattr(auto.datetime, "datetime", FixedDatetime)
    assert re.fullmatch(
        r"2026_01_31_12_34_56_optimize_result_[0-9a-f]{16}\.h5",
        auto.default_filename(store_type="optimize"),
    )


@pytest.mark.parametrize("history_file", ["h_{id}.csv", "h_{id}.h5"])
def test_auto_with_non_single_hdf5_history(
    tmp_path, monkeypatch, history_file
):
    monkeypatch.chdir(tmp_path)
    _run(
        "optimize",
        _rosen_problem(),
        filename="Auto",
        history_options=pypesto.HistoryOptions(
            storage_file=str(tmp_path / history_file)
        ),
    )
    saved = list(tmp_path.glob("*_optimize_result_*.h5"))
    assert len(saved) == 1
    assert OPTIMIZATION in _keys(saved[0])


def test_auto_checks_history_file_before_run(hdf5_file):
    calls = []
    _seed(hdf5_file, OPTIMIZATION)
    with pytest.raises(RuntimeError, match="already contains"):
        _run(
            "optimize",
            _rosen_problem(calls),
            filename="Auto",
            history_options=pypesto.HistoryOptions(storage_file=hdf5_file),
        )
    assert calls == []


V08_FILES = Path(__file__).parent / "v08_files"
V08_EXPECTED = json.loads((V08_FILES / "expected.json").read_text())

V08_LAZY_XFAIL = pytest.mark.xfail(
    strict=True,
    raises=KeyError,
    reason="lazy result cannot find histories in 0.8 files",
)


@pytest.fixture
def v08_files(tmp_path):
    """A copy of the 0.8.0 files, so tests never modify the checked-in ones."""
    shutil.copytree(V08_FILES, tmp_path, dirs_exist_ok=True)
    return tmp_path


@pytest.mark.parametrize(
    "lazy", [False, pytest.param(True, marks=V08_LAZY_XFAIL)]
)
@pytest.mark.parametrize(
    ("name", "has_history"),
    [("result_with_history", True), ("result_without_history", False)],
)
def test_read_v08_result(v08_files, name, has_history, lazy):
    """Read result files written by pyPESTO 0.8.0."""
    result = read_result(
        v08_files / f"{name}.h5",
        optimize=True,
        profile=True,
        sample=True,
        lazy=lazy,
    )

    for read, exp in zip(
        result.optimize_result.list, V08_EXPECTED["optimize"], strict=True
    ):
        for key, value in exp.items():
            np.testing.assert_allclose(read[key], value)
        history = read["history"]
        if not has_history:
            assert history is None
            continue
        exp_history = V08_EXPECTED["histories"][read["id"]]
        np.testing.assert_allclose(
            history.get_x_trace(), exp_history["x_trace"]
        )
        np.testing.assert_allclose(
            history.get_fval_trace(), exp_history["fval_trace"]
        )
    prof = result.profile_result.list[0][0]
    np.testing.assert_allclose(
        prof["ratio_path"], V08_EXPECTED["profile_ratio_path"]
    )
    np.testing.assert_allclose(prof["x_path"], V08_EXPECTED["profile_x_path"])
    np.testing.assert_allclose(
        result.sample_result["trace_x"], V08_EXPECTED["sample_trace_x"]
    )


@pytest.mark.parametrize(
    "name", ["live_history", "from_memory_history", "parallel_history"]
)
def test_load_v08_history(v08_files, name):
    """Load histories from files written by pyPESTO 0.8.0."""
    for id_, exp in V08_EXPECTED["histories"].items():
        history = pypesto.Hdf5History.load(id_, v08_files / f"{name}.h5")
        assert history.n_fval == exp["n_fval"]
        assert history.n_grad == exp["n_grad"]
        assert history.exitflag == exp["exitflag"]
        assert history.message == exp["message"]
        np.testing.assert_allclose(history.get_x_trace(), exp["x_trace"])
        np.testing.assert_allclose(history.get_fval_trace(), exp["fval_trace"])


@pytest.mark.parametrize(
    "name", ["live_history", "from_memory_history", "parallel_history"]
)
def test_optimization_result_from_v08_history(v08_files, name):
    """Build a result from the histories of a 0.8.0 history-only file."""
    expected = V08_EXPECTED["histories"]
    result = optimization_result_from_history(
        v08_files / f"{name}.h5", _rosen_problem()
    )
    assert {r["id"] for r in result.optimize_result.list} == set(expected)
    for read in result.optimize_result.list:
        np.testing.assert_allclose(
            read["fval"], min(expected[read["id"]]["fval_trace"])
        )


def test_codec_round_trip(tmp_path):
    """Arrays become datasets, scalars attributes, ``None`` is skipped."""
    values = {
        "floats": np.array([[1.5, 2.5], [3.5, 4.5]]),
        "ints": np.array([1, 2, 3]),
        "strings": np.array(["a", "bc"]),
        "scalar": 3.5,
        "count": 4,
        "text": "hello",
        "missing": None,
    }
    with h5py.File(tmp_path / "codec.h5", "w") as f:
        write_group(f, values)
        assert set(f) == {"floats", "ints", "strings"}
        assert set(f.attrs) == {"scalar", "count", "text"}
        decoded = read_group(f)

    assert set(decoded) == set(values) - {"missing"}
    for key in ("floats", "ints"):
        np.testing.assert_array_equal(decoded[key], values[key])
    assert [s.decode() for s in decoded["strings"]] == ["a", "bc"]
    assert (decoded["scalar"], decoded["count"], decoded["text"]) == (
        3.5,
        4,
        "hello",
    )
