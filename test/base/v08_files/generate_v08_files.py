"""Write the reference HDF5 files with the released pyPESTO 0.8.0.

Run in a throwaway environment, never in the development environment::

    uv venv env08 && uv pip install -p env08/bin/python pypesto==0.8.0
    env08/bin/python generate_v08_files.py

Writes the files and ``expected.json`` (versions and expected values) next to
this script. ``test_store.py`` reads them.
"""

import json
import os
import platform
import shutil
from pathlib import Path

import h5py
import numpy as np
import scipy
import scipy.optimize as so

import pypesto
import pypesto.optimize as optimize
import pypesto.profile as profile
import pypesto.sample as sample
from pypesto.store import write_result

here = Path(__file__).parent
N_STARTS = 2
MAXITER = 3


def new_problem():
    obj = pypesto.Objective(
        fun=so.rosen, grad=so.rosen_der, hess=so.rosen_hess
    )
    return pypesto.Problem(obj, lb=-2 * np.ones(2), ub=2 * np.ones(2))


def minimize(history_options, engine=None, **kwargs):
    np.random.seed(0)
    return optimize.minimize(
        new_problem(),
        optimizer=optimize.ScipyOptimizer(options={"maxiter": MAXITER}),
        n_starts=N_STARTS,
        history_options=history_options,
        engine=engine,
        progress_bar=False,
        **kwargs,
    )


def opt_summary(result):
    return [
        {k: np.asarray(r[k]).tolist() for k in ("x", "fval", "n_fval")}
        for r in result.optimize_result.list
    ]


def history_summary(h):
    return {
        "n_fval": int(h.n_fval),
        "n_grad": int(h.n_grad),
        "exitflag": h.exitflag,
        "message": h.message,
        "x_trace": np.asarray(h.get_x_trace()).tolist(),
        "fval_trace": np.asarray(h.get_fval_trace()).tolist(),
    }


def hist_options(file):
    return pypesto.HistoryOptions(trace_record=True, storage_file=str(file))


def histories(res):
    return {
        r["id"]: history_summary(r["history"])
        for r in res.optimize_result.list
    }


def dumps(obj):
    return json.dumps(obj, default=lambda o: o.item())


def main():
    os.chdir(here)  # relative paths make the external links relative
    for p in here.iterdir():
        if p.name.startswith(("live", "from_memory", "parallel", "result")):
            shutil.rmtree(p) if p.is_dir() else p.unlink()

    # Every scenario runs the same seeded problem, so all summaries must be
    # identical; the first one is stored, the others are asserted against it.
    expected = {}

    def check(key, value):
        # compare as JSON text: NaN != NaN, but both serialize alike
        assert dumps(expected.setdefault(key, value)) == dumps(value), key

    # live HDF5 history; its file holds only histories
    res = minimize(hist_options(here / "live_history.h5"))
    check("optimize", opt_summary(res))
    check("histories", histories(res))

    # history copied from a memory history
    mem = minimize(pypesto.HistoryOptions(trace_record=True))
    for r in mem.optimize_result.list:
        pypesto.Hdf5History.from_history(
            r["history"], here / "from_memory_history.h5", id_=r["id"]
        )
    check("histories", histories(mem))

    # parallel run: main file linking to one file per start
    res = minimize(
        pypesto.HistoryOptions(
            trace_record=True, storage_file="parallel_history{id}.h5"
        ),
        engine=pypesto.engine.MultiProcessEngine(n_procs=2),
    )
    assert (here / "parallel_history.h5").exists()
    check("optimize", opt_summary(res))
    check("histories", histories(res))

    # result files with optimization, profiling and sampling
    for name, with_history in (
        ("result_with_history.h5", True),
        ("result_without_history.h5", False),
    ):
        file = here / name
        res = minimize(hist_options(file) if with_history else None)
        problem = res.problem
        res = profile.parameter_profile(
            problem,
            res,
            profile_index=[0],
            optimizer=optimize.ScipyOptimizer(options={"maxiter": MAXITER}),
            progress_bar=False,
        )
        np.random.seed(0)
        res = sample.sample(
            problem,
            n_samples=20,
            sampler=sample.AdaptiveMetropolisSampler(
                options={"show_progress": False}
            ),
            x0=res.optimize_result.list[0]["x"],
            result=res,
        )
        write_result(res, file, overwrite=True)
        prof = res.profile_result.list[0][0]
        check("optimize", opt_summary(res))
        check("profile_ratio_path", np.asarray(prof["ratio_path"]).tolist())
        check("profile_x_path", np.asarray(prof["x_path"]).tolist())
        check("sample_trace_x", res.sample_result["trace_x"].tolist())
        if with_history:
            check("histories", histories(res))

    versions = {
        "pypesto": pypesto.__version__,
        "h5py": h5py.__version__,
        "hdf5": h5py.version.hdf5_version,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }
    (here / "expected.json").write_text(
        json.dumps(versions | expected, indent=1, default=lambda o: o.item())
    )


if __name__ == "__main__":
    main()
