"""Test the :class:`pypesto.History`."""

import os
import shutil
import tempfile
import unittest
from collections.abc import Sequence
from stat import S_IMODE, S_IWGRP, S_IWOTH, S_IWRITE

import h5py
import numpy as np
import pytest
import scipy.optimize as so
from numpy.testing import assert_array_almost_equal

import pypesto
import pypesto.optimize as optimize
from pypesto import (
    CsvAmiciHistory,
    CsvHistory,
    Hdf5AmiciHistory,
    Hdf5History,
    HistoryOptions,
    MemoryHistory,
    ObjectiveBase,
)
from pypesto.C import FVAL, GRAD, HESS, RES, SRES, X
from pypesto.engine import (
    MultiProcessEngine,
    MultiThreadEngine,
    SingleCoreEngine,
)

from ..util import CRProblem, load_amici_objective, rosen_for_sensi


class HistoryTest(unittest.TestCase):
    problem: pypesto.Problem = None
    optimizer: optimize.Optimizer = None
    obj: ObjectiveBase = None
    history_options: HistoryOptions = None
    ub: np.ndarray = None
    lb: np.ndarray = None
    x_fixed_indices = None
    x_fixed_vals = None
    fix_pars = True

    def check_history(self):
        kwargs = {
            "objective": self.obj,
            "ub": self.ub,
            "lb": self.lb,
        }
        if self.fix_pars:
            kwargs = {
                **kwargs,
                **{
                    "x_fixed_indices": self.x_fixed_indices,
                    "x_fixed_vals": self.x_fixed_indices,
                },
            }
        self.problem = pypesto.Problem(**kwargs)
        self.problem.startpoint_method = pypesto.startpoint.uniform

        optimize_options = pypesto.optimize.OptimizeOptions(
            allow_failed_starts=False,
            history_beats_optimizer=True,
        )

        self.history_options.trace_save_iter = 1

        for storage_type in [".csv", ".hdf5", None]:
            with tempfile.TemporaryDirectory(dir=".") as tmpdir:
                if storage_type == ".csv":
                    _, fn = tempfile.mkstemp(
                        "_{id}" + storage_type, dir=tmpdir
                    )
                else:
                    _, fn = tempfile.mkstemp(storage_type, dir=tmpdir)
                self.history_options.storage_file = fn
                if storage_type is None:
                    self.history_options.storage_file = None

                n_starts = 1

                result = pypesto.optimize.minimize(
                    problem=self.problem,
                    optimizer=self.optimizer,
                    n_starts=n_starts,
                    options=optimize_options,
                    history_options=self.history_options,
                    progress_bar=False,
                )

                for istart, start in enumerate(result.optimize_result.list):
                    if self.history_options.storage_file:
                        # make file read-only. all checks still have to pass.
                        filename = self.history_options.storage_file.format(
                            id=str(istart)
                        )
                        current = S_IMODE(os.lstat(filename).st_mode)
                        os.chmod(
                            filename, current & ~S_IWRITE & ~S_IWGRP & ~S_IWOTH
                        )

                    self.check_reconstruct_history(start, str(istart))
                    self.check_load_from_file(start, str(istart))
                    self.check_history_consistency(start)

                # check that we can also aggregate from multiple files.
                # load more results than what is generated to check whether
                # this also works in case of incomplete results.
                if storage_type is not None:
                    optimize.read_results_from_file(
                        self.problem,
                        self.history_options,
                        n_starts=n_starts + 1,
                    )
                else:
                    with pytest.raises(ValueError):
                        optimize.read_results_from_file(
                            self.problem,
                            self.history_options,
                            n_starts=n_starts,
                        )

    def check_load_from_file(self, start: pypesto.OptimizerResult, id: str):
        """Verify we can reconstitute OptimizerResult from history file"""
        if isinstance(start.history, MemoryHistory):
            return
        assert isinstance(start.history, (CsvHistory, Hdf5History))

        rstart = optimize.read_result_from_file(
            self.problem, self.history_options, id
        )

        result_attributes = [
            key
            for key in start.keys()
            if key
            not in ["history", "message", "exitflag", "time", "optimizer"]
        ]
        for attr in result_attributes:
            # if we didn't record we can't recover the value
            if not self.history_options.get(f"trace_record_{attr}", True):
                continue

            # note that we can expect slight deviations in grad when using
            # a ls optimizer since history computes this from res
            # with sensitivities activated while the optimizer uses a res
            # without sensitivities activated. If this fails too often,
            # increase atol
            if start[attr] is None:
                continue  # reconstituted may carry more information
            if attr in ["sres", "grad", "hess"] and rstart[attr] is None:
                continue  # may not always recover those
            elif isinstance(start[attr], np.ndarray):
                assert np.allclose(
                    start[attr],
                    rstart[attr],
                    equal_nan=True,
                    atol=1e-2,
                ), attr
            elif isinstance(start[attr], float):
                assert np.isclose(start[attr], rstart[attr], equal_nan=True), (
                    attr
                )
            else:
                assert start[attr] == rstart[attr], attr

    def check_reconstruct_history(
        self, start: pypesto.OptimizerResult, id: str
    ):
        """verify we can reconstruct history objects from csv/hdf5 files"""

        if isinstance(start.history, MemoryHistory):
            return

        assert isinstance(start.history, (CsvHistory, Hdf5History))

        if isinstance(start.history, CsvHistory):
            reconst_history = CsvHistory(
                file=self.history_options.storage_file.format(id=id),
                x_names=[
                    self.problem.x_names[ix]
                    for ix in self.problem.x_free_indices
                ],
                options=self.history_options,
                load_from_file=True,
            )
        else:
            reconst_history = Hdf5History(
                file=self.history_options.storage_file.format(id=id),
                id=id,
                options=self.history_options,
            )
        history_attributes = [
            a
            for a in dir(start.history)
            if not a.startswith("__")
            and not callable(getattr(start.history, a))
            and a
            not in [
                "options",
                "_abc_impl",
                "_start_time",
                "start_time",
                "_trace",
                "x_names",
                "editable",
            ]
            # exitflag and message are not stored in CsvHistory
            and (
                not isinstance(start.history, CsvHistory)
                or a not in ["_exitflag", "_message", "exitflag", "message"]
            )
        ]
        for attr in history_attributes:
            assert getattr(start.history, attr) == getattr(
                reconst_history, attr
            ), attr

        assert len(start.history) == len(reconst_history)

        history_entries = [X, FVAL, GRAD, HESS, RES, SRES]

        for entry in history_entries:
            original_trace = getattr(start.history, f"get_{entry}_trace")()
            reconst_trace = getattr(reconst_history, f"get_{entry}_trace")()
            for iteration in range(len(original_trace)):
                # comparing nan and None difficult
                if original_trace[iteration] is None:
                    assert reconst_trace[iteration] is None
                if np.isnan(original_trace[iteration]).all():
                    assert np.isnan(reconst_trace[iteration]).all()
                np.testing.assert_allclose(
                    reconst_trace[iteration],
                    original_trace[iteration],
                    rtol=1e-14,
                    atol=1e-14,
                )

    def check_history_consistency(self, start: pypesto.OptimizerResult):
        def xfull(x_trace):
            return self.problem.get_full_vector(x_trace)

        if isinstance(start.history, (CsvHistory, Hdf5History)):
            # get index of optimal parameter
            ix_admit = [
                ix
                for ix, x in enumerate(start.history.get_x_trace())
                if np.all(x >= self.problem.lb)
                and np.all(x <= self.problem.ub)
            ]
            it_final = np.nanargmin(start.history.get_fval_trace(ix_admit))
            if isinstance(it_final, np.ndarray):
                it_final = it_final[0]
            it_final = ix_admit[it_final]

            it_start = int(
                np.where(
                    np.logical_not(np.isnan(start.history.get_fval_trace()))
                )[0][0]
            )
            assert np.allclose(
                xfull(start.history.get_x_trace(it_start)), start.x0
            ), type(start.history)
            assert np.allclose(
                xfull(start.history.get_x_trace(it_final)), start.x
            ), type(start.history)
            assert np.isclose(
                start.history.get_fval_trace(it_start), start.fval0
            ), type(start.history)

        funs = {
            FVAL: self.obj.get_fval,
            GRAD: self.obj.get_grad,
            HESS: self.obj.get_hess,
            RES: self.obj.get_res,
            SRES: self.obj.get_sres,
        }

        for var, fun in funs.items():
            for it in range(len(start.history)):
                x_full = xfull(start.history.get_x_trace(it))
                val = getattr(start.history, f"get_{var}_trace")(it)
                fun_val = fun(x_full)

                if not getattr(
                    self.history_options, f"trace_record_{var}", True
                ):
                    assert np.isnan(val)
                    continue
                if np.all(np.isnan(val)):
                    continue
                if var in [FVAL]:
                    # note that we can expect slight deviations here since
                    # this fval/chi2 may be computed without sensitivities
                    # while the result here may be computed with
                    # sensitivities activated. If this fails too often,
                    # increase atol/rtol
                    assert np.isclose(val, fun_val, rtol=1e-3, atol=1e-4), var
                elif var in [RES]:
                    # note that we can expect slight deviations here since
                    # this res is computed without sensitivities while the
                    # result here may be computed with sensitivities
                    # activated. If this fails too often, increase atol/rtol
                    assert np.allclose(val, fun_val, rtol=1e-3, atol=1e-4), var
                elif var in [SRES]:
                    assert np.allclose(
                        val,
                        fun_val[:, self.problem.x_free_indices],
                    ), var
                elif var in [GRAD]:
                    assert np.allclose(
                        val,
                        self.problem.get_reduced_vector(fun_val),
                    ), var
                elif var in [HESS]:
                    assert np.allclose(
                        val,
                        self.problem.get_reduced_matrix(fun_val),
                    ), var
                else:
                    raise RuntimeError("missing test implementation")


class ResModeHistoryTest(HistoryTest):
    @classmethod
    def setUpClass(cls):
        cls.optimizer = pypesto.optimize.ScipyOptimizer(
            method="ls_trf", options={"max_nfev": 100}
        )
        cls.obj, _ = load_amici_objective("conversion_reaction")

        cls.lb = -2 * np.ones((1, 2))
        cls.ub = 2 * np.ones((1, 2))
        cls.x_fixed_indices = [0]
        cls.x_fixed_vals = [-0.3]

    def test_trace_no_grad(self):
        self.history_options = HistoryOptions(
            trace_record=True,
            trace_record_grad=False,
        )

        self.check_history()

    def test_trace_grad(self):
        self.history_options = HistoryOptions(
            trace_record=True,
            trace_record_grad=True,
        )

        self.check_history()

    def test_trace_all(self):
        self.history_options = HistoryOptions(
            trace_record=True,
            trace_record_grad=True,
            trace_record_hess=True,
            trace_record_res=True,
            trace_record_sres=True,
        )

        self.fix_pars = False
        self.check_history()

    def test_trace_all_aggregated(self):
        self.history_options = HistoryOptions(
            trace_record=True,
            trace_record_grad=True,
            trace_record_hess=True,
            trace_record_res=True,
            trace_record_sres=True,
        )

        self.obj = pypesto.objective.AggregatedObjective([self.obj, self.obj])
        self.fix_pars = False
        self.check_history()


class CRResModeHistoryTest(HistoryTest):
    """Residual method test based on the conversion reaction model.

    This is useful to check that everything works also for a simple Objective,
    not only an AmiciObjective.
    """

    @classmethod
    def setUpClass(cls):
        cls.optimizer = pypesto.optimize.ScipyOptimizer(
            method="ls_trf", options={"max_nfev": 100}
        )
        problem = CRProblem()
        cls.obj = problem.get_objective(fim_for_hess=True)

        cls.lb = problem.lb
        cls.ub = problem.ub
        cls.x_fixed_indices = []
        cls.x_fixed_vals = []

    def test_trace_all(self):
        self.history_options = HistoryOptions(
            trace_record=True,
            trace_record_grad=True,
            trace_record_hess=True,
            trace_record_res=True,
            trace_record_sres=True,
        )

        self.fix_pars = False
        self.check_history()


class FunModeHistoryTest(HistoryTest):
    @classmethod
    def setUpClass(cls):
        cls.optimizer = pypesto.optimize.ScipyOptimizer(
            method="trust-exact",
            options={"maxiter": 100},
        )

        cls.lb = 0 * np.ones((1, 2))
        cls.ub = 1 * np.ones((1, 2))
        cls.x_fixed_indices = [0]
        cls.x_fixed_vals = [0.0]

    def test_trace_grad(self):
        self.obj = rosen_for_sensi(
            max_sensi_order=2,
            integrated=False,
        )["obj"]

        self.history_options = HistoryOptions(
            trace_record=True,
            trace_record_grad=True,
            trace_record_hess=False,
        )
        with pytest.warns(RuntimeWarning, match="cannot handle bounds"):
            self.check_history()

    def test_trace_grad_integrated(self):
        self.obj = rosen_for_sensi(
            max_sensi_order=2,
            integrated=True,
        )["obj"]

        self.history_options = HistoryOptions(
            trace_record=True,
            trace_record_grad=True,
            trace_record_hess=False,
        )
        # Expect RuntimeWarning since we cannot handle bounds and
        # UserWarning for integrated=True
        with pytest.warns(Warning) as warninfo:
            self.check_history()
        warns = {warn.category for warn in warninfo}
        expected_warns = {RuntimeWarning, UserWarning}
        assert warns == expected_warns

    def test_trace_all(self):
        self.obj = rosen_for_sensi(
            max_sensi_order=2,
            integrated=False,
        )["obj"]

        self.history_options = HistoryOptions(
            trace_record=True,
            trace_record_grad=True,
            trace_record_hess=True,
            trace_record_res=True,
            trace_record_sres=True,
        )
        self.fix_pars = False
        with pytest.warns(RuntimeWarning, match="cannot handle bounds"):
            self.check_history()

    def test_trace_all_aggregated(self):
        self.obj = rosen_for_sensi(max_sensi_order=2, integrated=False)["obj"]

        self.history_options = HistoryOptions(
            trace_record=True,
            trace_record_grad=True,
            trace_record_hess=True,
            trace_record_res=True,
            trace_record_sres=True,
        )
        self.obj = pypesto.objective.AggregatedObjective([self.obj, self.obj])
        self.fix_pars = False
        with pytest.warns(RuntimeWarning, match="cannot handle bounds"):
            self.check_history()


class CRFunModeHistoryTest(HistoryTest):
    """Function method test based on the conversion reaction model.

    This is useful to check that everything works also for a simple Objective,
    not only an AmiciObjective.
    """

    @classmethod
    def setUpClass(cls):
        cls.optimizer = pypesto.optimize.ScipyOptimizer(
            method="trust-exact", options={"maxiter": 100}
        )
        problem = CRProblem()
        cls.obj = problem.get_objective(fim_for_hess=True)

        cls.lb = problem.lb
        cls.ub = problem.ub
        cls.x_fixed_indices = []
        cls.x_fixed_vals = []

    def test_trace_all(self):
        self.history_options = HistoryOptions(
            trace_record=True,
            trace_record_grad=True,
            trace_record_hess=True,
            trace_record_res=True,
            trace_record_sres=True,
        )

        self.fix_pars = False
        with pytest.warns(RuntimeWarning, match="cannot handle bounds"):
            self.check_history()


@pytest.fixture(params=["memory", "csv", "hdf5", ""])
def history(request) -> pypesto.HistoryBase:
    # initialize history with the requested backend
    if request.param == "memory":
        history = pypesto.MemoryHistory(options={"trace_record": True})
    elif request.param == "csv":
        file = tempfile.mkstemp(suffix=".csv")[1]
        history = pypesto.CsvHistory(file, options={"trace_record": True})
    elif request.param == "hdf5":
        file = tempfile.mkstemp(suffix=".hdf5")[1]
        history = pypesto.Hdf5History(
            id="id", file=file, options={"trace_record": True}
        )
    elif request.param == "":
        history = pypesto.CountHistory()
    else:
        raise ValueError("Unknown history type")

    # add some entries to the history
    for _ in range(10):
        result = {FVAL: np.random.randn(), GRAD: np.random.randn(7)}
        history.update(np.random.randn(7), (0, 1), "mode_fun", result)
    history.finalize(message="some message", exitflag="some flag")

    return history


def test_history_properties(history: pypesto.HistoryBase):
    assert history.n_fval == 10
    assert history.n_grad == 10
    assert history.n_hess == 0
    assert history.n_res == 0
    assert history.n_sres == 0
    assert history.exitflag == "some flag"
    assert history.message == "some message"

    if not history.implements_trace():
        with pytest.raises(NotImplementedError):
            history.get_fval_trace()
    else:
        fvals = history.get_fval_trace()
        assert len(fvals) == 10
        assert all(np.isfinite(fvals))

    if not history.implements_trace():
        with pytest.raises(NotImplementedError):
            history.get_grad_trace()
    else:
        grads = history.get_grad_trace()
        assert len(grads) == 10
        assert len(grads[0]) == 7

    # assert x values are not all the same
    if history.implements_trace():
        xs = np.array(history.get_x_trace())
        assert np.all(xs[:-1] != xs[-1])

        ress = history.get_res_trace()
        assert all(np.isnan(res) for res in ress)


def test_trace_subset(history: pypesto.HistoryBase):
    """Test whether selecting only a trace subset works."""
    if not history.implements_trace():
        return

    arr = list(range(0, len(history), 2))

    for var in [
        "fval",
        "grad",
        "hess",
        "res",
        "sres",
        "x",
        "time",
    ]:
        getter = getattr(history, f"get_{var}_trace")
        full_trace = getter()
        partial_trace = getter(arr)

        # check partial traces coincide
        assert len(partial_trace) == len(arr), var
        for a, b in zip(
            partial_trace, [full_trace[i] for i in arr], strict=True
        ):
            assert np.all(a == b) or np.isnan(a) and np.isnan(b), var

        # check sequence type
        assert isinstance(full_trace, Sequence), var
        assert isinstance(partial_trace, Sequence), var

        # check individual type
        val = getter(0)
        if var in ["fval", "time"]:
            assert isinstance(val, float), var
        else:
            assert isinstance(val, np.ndarray) or np.isnan(val), var


def test_hdf5_history_mp():
    """Test whether hdf5-History works with a MultiProcessEngine."""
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

    optimizer1 = pypesto.optimize.ScipyOptimizer(options={"maxiter": 10})
    optimizer2 = pypesto.optimize.ScipyOptimizer(options={"maxiter": 10})

    with tempfile.TemporaryDirectory(dir=".") as tmpdirname:
        _, fn = tempfile.mkstemp(".hdf5", dir=f"{tmpdirname}")

        history_options_mp = pypesto.HistoryOptions(
            trace_record=True, storage_file=fn
        )
        history_options_mem = pypesto.HistoryOptions(trace_record=True)
        # optimize with Memory History
        result_hdf5_mem = pypesto.optimize.minimize(
            problem=problem1,
            optimizer=optimizer1,
            n_starts=n_starts,
            history_options=history_options_mem,
            engine=MultiProcessEngine(),
            progress_bar=False,
        )

        # optimizing with history saved in hdf5 and MultiProcessEngine
        result_memory_mp = pypesto.optimize.minimize(
            problem=problem2,
            optimizer=optimizer2,
            n_starts=n_starts,
            history_options=history_options_mp,
            engine=MultiProcessEngine(),
            progress_bar=False,
        )

        history_entries = [X, FVAL, GRAD, HESS, RES, SRES]
        assert len(result_hdf5_mem.optimize_result.list) == len(
            result_memory_mp.optimize_result.list
        )
        for mp_res in result_memory_mp.optimize_result.list:
            for mem_res in result_hdf5_mem.optimize_result.list:
                if mp_res["id"] == mem_res["id"]:
                    for entry in history_entries:
                        hdf5_entry_trace = getattr(
                            mp_res["history"], f"get_{entry}_trace"
                        )()
                        mem_entry_trace = getattr(
                            mem_res["history"], f"get_{entry}_trace"
                        )()
                        for iteration in range(len(hdf5_entry_trace)):
                            # comparing nan and None difficult
                            if (
                                hdf5_entry_trace[iteration] is None
                                or np.isnan(hdf5_entry_trace[iteration]).all()
                            ):
                                continue
                            np.testing.assert_array_equal(
                                mem_entry_trace[iteration],
                                hdf5_entry_trace[iteration],
                            )


def test_hdf5_amici_history():
    objective1 = pypesto.Objective(
        fun=so.rosen, grad=so.rosen_der, hess=so.rosen_hess
    )
    objective2 = load_amici_objective("conversion_reaction")[0]
    lb = -2 * np.ones((1, 2))
    ub = 2 * np.ones((1, 2))
    problem1 = pypesto.Problem(objective=objective1, lb=lb, ub=ub)
    problem2 = pypesto.Problem(objective=objective2, lb=lb, ub=ub)

    optimizer = pypesto.optimize.ScipyOptimizer(options={"maxiter": 10})

    with tempfile.TemporaryDirectory(dir=".") as tmpdirname:
        for f_ext, amici_history_class in zip(
            [".csv", ".hdf5"], [CsvAmiciHistory, Hdf5AmiciHistory], strict=True
        ):
            _, fn = tempfile.mkstemp(f_ext, "{id}", dir=f"{tmpdirname}")

            history_options = pypesto.HistoryOptions(
                trace_record=True, storage_file=fn
            )

            result1 = pypesto.optimize.minimize(
                problem=problem1,
                optimizer=optimizer,
                n_starts=1,
                history_options=history_options,
                progress_bar=False,
            )
            assert not isinstance(
                result1.optimize_result.list[0].history, amici_history_class
            )
            os.remove(fn)
            os.remove(fn.replace("{id}", "0"))

            # optimizing with amici history saved in hdf5
            result2 = pypesto.optimize.minimize(
                problem=problem2,
                optimizer=optimizer,
                n_starts=1,
                history_options=history_options,
                progress_bar=False,
            )
            history = result2.optimize_result.list[0].history
            assert isinstance(history, amici_history_class)

            assert np.all(
                history.get_cpu_time_total_trace()
                >= history.get_preeq_time_trace()
            )
            assert np.all(
                history.get_cpu_time_total_trace()
                >= history.get_preeq_timeB_trace()
            )
            assert np.all(
                history.get_cpu_time_total_trace()
                >= history.get_posteq_time_trace()
            )
            assert np.all(
                history.get_cpu_time_total_trace()
                >= history.get_posteq_timeB_trace()
            )


def test_trim_history():
    """
    Test whether the history gets correctly trimmed to be monotonically
    decreasing.
    """
    problem = CRProblem()
    pypesto_problem = problem.get_problem()

    optimizer = pypesto.optimize.ScipyOptimizer()
    history_options = pypesto.HistoryOptions(trace_record=True)
    result = pypesto.optimize.minimize(
        problem=pypesto_problem,
        optimizer=optimizer,
        n_starts=1,
        history_options=history_options,
        progress_bar=False,
    )
    fval_trace = result.optimize_result.list[0].history.get_fval_trace()
    fval_trace_trimmed = result.optimize_result.list[0].history.get_fval_trace(
        trim=True
    )
    fval_trimmed_man = []
    fval_current = np.inf
    for fval_i in fval_trace:
        if fval_i <= fval_current:
            fval_trimmed_man.append(fval_i)
            fval_current = fval_i
    assert fval_trace_trimmed == fval_trimmed_man


def test_hd5_history_from_other(history: pypesto.HistoryBase):
    """Check that we can copy different histories to HDF5 and that the re-loaded history matches the original one."""
    hdf5_file = tempfile.mkstemp(suffix=".h5")[1]
    pypesto.Hdf5History.from_history(history, hdf5_file, id_="0")

    # write a second time to test `overwrite` argument
    with pytest.raises(RuntimeError, match="already exists"):
        pypesto.Hdf5History.from_history(
            history, hdf5_file, id_="0", overwrite=False
        )
    copied = pypesto.Hdf5History.from_history(
        history, hdf5_file, id_="0", overwrite=True
    )

    assert copied.n_fval == history.n_fval
    assert copied.n_grad == history.n_grad
    assert copied.n_hess == history.n_hess
    assert copied.n_res == history.n_res
    assert copied.n_sres == history.n_sres
    assert copied.exitflag == history.exitflag
    assert copied.message == history.message
    assert copied.start_time == history.start_time

    if history.implements_trace():
        assert_array_almost_equal(copied.get_x_trace(), history.get_x_trace())
        assert_array_almost_equal(
            copied.get_fval_trace(), history.get_fval_trace()
        )
        assert_array_almost_equal(
            copied.get_grad_trace(), history.get_grad_trace()
        )
        assert_array_almost_equal(
            copied.get_time_trace(), history.get_time_trace()
        )
        assert_array_almost_equal(
            copied.get_res_trace(), history.get_res_trace()
        )
        assert_array_almost_equal(
            copied.get_sres_trace(), history.get_sres_trace()
        )
        assert_array_almost_equal(
            copied.get_chi2_trace(), history.get_chi2_trace()
        )
        assert_array_almost_equal(
            copied.get_schi2_trace(), history.get_schi2_trace()
        )


def _mp_minimize(
    fn, n_starts=2, result=None, engine=None, history_options=None, **kwargs
):
    """Cheap parallel minimize with an HDF5 history."""
    problem = pypesto.Problem(
        objective=pypesto.Objective(fun=so.rosen, grad=so.rosen_der),
        lb=-2 * np.ones(2),
        ub=2 * np.ones(2),
    )
    options = history_options or pypesto.HistoryOptions(
        trace_record=True, storage_file=str(fn)
    )
    return optimize.minimize(
        problem,
        optimizer=optimize.ScipyOptimizer(options={"maxiter": 3}),
        n_starts=n_starts,
        history_options=options,
        engine=engine or MultiProcessEngine(n_procs=2),
        progress_bar=False,
        result=result,
        **kwargs,
    )


def _history_ids(fn):
    with h5py.File(fn, "r") as f:
        return sorted(f["history"].keys())


def test_parallel_history_merge_keeps_and_copies(tmp_path):
    """Merged file is self-contained, keeps earlier content, parts removed."""

    fn = tmp_path / "hist.h5"
    first = _mp_minimize(fn, filename=str(fn))
    with h5py.File(fn, "a") as f:
        f.require_group("profiling").attrs["marker"] = 1
    second = _mp_minimize(fn, result=first, filename=str(fn), overwrite=True)

    ids = _history_ids(fn)
    assert len(ids) == 4
    with h5py.File(fn, "r") as f:
        assert {"problem", "optimization", "profiling"} <= set(f.keys())
        assert f["profiling"].attrs["marker"] == 1
    # parts and their folder are gone
    assert not (tmp_path / "hist").exists()
    # returned results read from the combined file, after it is moved
    moved = tmp_path / "moved.h5"
    shutil.move(fn, moved)
    for res in second.optimize_result.list:
        assert res.history.file == str(fn)
        res.history.file = str(moved)
        assert len(res.history.get_fval_trace()) > 0


def test_parallel_history_options_unchanged(tmp_path):
    fn = str(tmp_path / "hist.h5")
    options = pypesto.HistoryOptions(trace_record=True, storage_file=fn)
    _mp_minimize(fn, history_options=options)
    assert options.storage_file == fn

    class BoomEngine(MultiProcessEngine):
        def execute(self, *args, **kwargs):
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        _mp_minimize(
            fn,
            history_options=options,
            engine=BoomEngine(n_procs=2),
            ids=["a", "b"],
        )
    assert options.storage_file == fn


def test_parallel_history_merge_failure_keeps_parts(
    tmp_path, monkeypatch, caplog
):
    def broken_copy(*args, **kwargs):
        raise OSError("copy failed")

    monkeypatch.setattr(h5py.File, "copy", broken_copy)
    fn = tmp_path / "hist.h5"
    result = _mp_minimize(fn)
    assert len(result.optimize_result.list) == 2
    assert len(list((tmp_path / "hist").glob("*.h5"))) == 2
    assert str(tmp_path / "hist") in caplog.text
    for res in result.optimize_result.list:
        assert res.history.file.startswith(str(tmp_path / "hist"))
        assert len(res.history.get_fval_trace()) > 0


def test_parallel_history_merge_with_failed_start(tmp_path):
    """A start failing before its first evaluation does not break merging."""
    bad = np.array([1.5, 1.5])

    def fun(x):
        if np.allclose(x, bad):
            raise RuntimeError("failing start")
        return so.rosen(x)

    problem = pypesto.Problem(
        objective=pypesto.Objective(fun=fun, grad=so.rosen_der),
        lb=-2 * np.ones(2),
        ub=2 * np.ones(2),
        x_guesses=np.array([bad, [0.5, 0.5]]),
    )
    fn = tmp_path / "hist.h5"
    result = optimize.minimize(
        problem,
        optimizer=optimize.ScipyOptimizer(options={"maxiter": 3}),
        n_starts=2,
        history_options=pypesto.HistoryOptions(
            trace_record=True, storage_file=str(fn)
        ),
        engine=MultiThreadEngine(n_threads=2),
        progress_bar=False,
        # first start is the failing one
        ids=["0", "1"],
    )
    assert len(result.optimize_result.list) == 2
    assert _history_ids(fn) == ["0", "1"]
    with h5py.File(fn, "r") as f:
        assert f["history/0/messages"].attrs["exitflag"] == -1
    assert not (tmp_path / "hist").exists()
    # every history, including the failed start's, stays readable
    assert all(r.history.n_fval >= 0 for r in result.optimize_result.list)


@pytest.mark.parametrize("storage", [None, "h_{id}.csv", "h.h5"])
def test_failed_start_finalizes_history(tmp_path, storage):
    """A failed start's history records message and exit flag -1."""

    def fun(x):
        raise RuntimeError("failing start")

    result = optimize.minimize(
        pypesto.Problem(
            objective=pypesto.Objective(fun=fun, grad=so.rosen_der),
            lb=-2 * np.ones(2),
            ub=2 * np.ones(2),
        ),
        n_starts=1,
        history_options=pypesto.HistoryOptions(
            trace_record=True,
            storage_file=storage and str(tmp_path / storage),
        ),
        progress_bar=False,
    )
    history = result.optimize_result.list[0].history
    assert history.exitflag == -1
    assert "failing start" in history.message


def test_hdf5_history_usable_after_failed_write(tmp_path):
    """A write that raised leaves no closed file handle behind."""
    fn = str(tmp_path / "h.h5")
    pypesto.Hdf5History(id="0", file=fn).finalize(exitflag=0)
    history = pypesto.Hdf5History(id="0", file=fn)
    with pytest.raises(ValueError, match="already used"):
        history.finalize(exitflag=-1)
    assert len(history) == 0
    assert history.n_fval == 0


@pytest.mark.parametrize("name", ["h.h5", "h_{id}.h5"])
@pytest.mark.parametrize("parallel", [False, True])
def test_rerun_into_history_file_raises_before_run(tmp_path, name, parallel):
    """Reusing ids of an HDF5 history file raises before any evaluation."""
    fn = tmp_path / name
    engine = MultiProcessEngine(n_procs=2) if parallel else SingleCoreEngine()
    _mp_minimize(fn, engine=engine)
    before = {p: p.stat().st_mtime_ns for p in tmp_path.iterdir()}

    calls = []
    problem = pypesto.Problem(
        objective=pypesto.Objective(
            fun=lambda x: calls.append(1) or so.rosen(x)
        ),
        lb=-2 * np.ones(2),
        ub=2 * np.ones(2),
    )
    options = pypesto.HistoryOptions(trace_record=True, storage_file=fn)
    with pytest.raises(ValueError, match="already holds"):
        optimize.minimize(
            problem,
            n_starts=2,
            history_options=options,
            engine=engine,
            progress_bar=False,
            ids=["x", "1"],
            filename="Auto",
            overwrite=True,
        )
    assert not calls
    assert {p: p.stat().st_mtime_ns for p in tmp_path.iterdir()} == before


@pytest.mark.parametrize(
    "suffix, as_path, parallel",
    [("csv", False, False), ("h5", True, False), ("h5", True, True)],
)
def test_load_template_with_extra_braces(tmp_path, suffix, as_path, parallel):
    """Histories written to ``{run}/h_{id}`` load back (both layouts)."""
    folder = tmp_path / "{run}"
    folder.mkdir()
    file = folder / f"h_{{id}}.{suffix}"
    file = file if as_path else str(file)
    engine = MultiProcessEngine(n_procs=2) if parallel else SingleCoreEngine()
    options = pypesto.HistoryOptions(trace_record=True, storage_file=file)
    result = _mp_minimize(file, engine=engine, history_options=options)
    problem = pypesto.Problem(
        objective=pypesto.Objective(fun=so.rosen),
        lb=-2 * np.ones(2),
        ub=2 * np.ones(2),
    )

    loaded = optimize.read_results_from_file(
        problem, pypesto.HistoryOptions(storage_file=file), 2
    )
    assert len(loaded.optimize_result) == 2
    assert loaded.optimize_result[0].fval == pytest.approx(
        result.optimize_result[0].fval
    )
    if parallel:
        # the caller's unchanged template finds the combined file
        res = optimize.optimization_result_from_history(file, problem)
        assert len(res.optimize_result) == 2


def test_path_single_hdf5_auto_filename(tmp_path):
    """A ``Path`` HDF5 history file is reused by ``filename="Auto"``."""
    file = tmp_path / "h.h5"
    options = pypesto.HistoryOptions(trace_record=True, storage_file=file)
    _mp_minimize(
        file,
        engine=SingleCoreEngine(),
        history_options=options,
        filename="Auto",
    )
    assert file.exists()
    assert len(list(tmp_path.glob("*.h5"))) == 1


def test_newer_combined_file_wins(tmp_path):
    """With a per-start and a combined file holding a start, the newer is read."""
    file = str(tmp_path / "h_{id}.h5")
    _mp_minimize(file, n_starts=1, engine=SingleCoreEngine())
    os.utime(tmp_path / "h_0.h5", (1, 1))
    result = _mp_minimize(file)

    problem = pypesto.Problem(
        objective=pypesto.Objective(fun=so.rosen),
        lb=-2 * np.ones(2),
        ub=2 * np.ones(2),
    )
    loaded = optimize.read_results_from_file(
        problem, pypesto.HistoryOptions(storage_file=file), 2
    )
    n_fval = {r.id: r.n_fval for r in result.optimize_result}
    assert {r.id: r.n_fval for r in loaded.optimize_result} == n_fval
