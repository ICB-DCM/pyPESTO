"""Include functions for saving various results to hdf5."""

from __future__ import annotations

import logging
import os
from numbers import Integral
from pathlib import Path

import h5py
import numpy as np

from .. import OptimizeResult, OptimizerResult
from ..C import OPTIMIZATION, PROBLEM, PROFILING, SAMPLING
from ..result import Result, SampleResult
from .hdf5 import (
    warn_deprecated_class,
    write_array,
    write_float_array,
    write_group,
)

logger = logging.getLogger(__name__)


def check_overwrite(f: h5py.File | h5py.Group, overwrite: bool, target: str):
    """
    Check whether target already exists.

    Sends a warning if ``overwrite=False``, deletes the target if
    ``overwrite=True``.

    Attributes
    ----------
    f: file or group where existence of a group with the path group_path
       should be checked
    target: name of the group, whose existence is checked
    overwrite: if ``True``, it deletes the target in ``f``
    """
    if target in f:
        if overwrite:
            del f[target]
        else:
            raise RuntimeError(
                f"File `{f.file.filename}` already exists and contains "
                f"information about {target} result. "
                f"If you wish to overwrite the file, set "
                f"`overwrite=True`."
            )


def check_sections(filename: str | Path, sections: list[str], overwrite: bool):
    """Raise if `filename` exists and already holds one of `sections`."""
    # an empty file (e.g. from `tempfile.NamedTemporaryFile`) holds nothing
    if (
        overwrite
        or not os.path.exists(filename)
        or os.path.getsize(filename) == 0
    ):
        return
    with h5py.File(filename, "r") as f:
        for section in sections:
            if section in f:
                raise RuntimeError(
                    f"File `{filename}` already contains {section} results. "
                    "Choose a different filename or set `overwrite=True`."
                )


def _write_problem(f: h5py.File, problem, overwrite: bool = False) -> None:
    """Write the problem section; an existing one is kept unless overwritten."""
    if PROBLEM in f and not overwrite:
        return
    check_overwrite(f, overwrite, PROBLEM)
    attrs_to_save = [
        a
        for a in dir(problem)
        if not a.startswith("__")
        and not callable(getattr(problem, a))
        and not hasattr(type(problem), a)
    ]

    problem_grp = f.create_group(PROBLEM)
    # save the configuration
    f[f"{PROBLEM}/config"] = str(problem.objective.get_config())

    for problem_attr in attrs_to_save:
        value = getattr(problem, problem_attr)
        if isinstance(value, (list, np.ndarray)):
            value = np.asarray(value)
            if value.size:
                write_array(problem_grp, problem_attr, value)
        elif isinstance(value, (Integral, str)):
            problem_grp.attrs[problem_attr] = value


def _write_optimizer_result(
    results_grp: h5py.Group, result: OptimizerResult, overwrite: bool = False
) -> None:
    """Write an OptimizerResult to the given group."""
    sub_group_id = result["id"]
    check_overwrite(results_grp, overwrite, sub_group_id)
    start_grp = results_grp.require_group(sub_group_id)
    write_group(start_grp, {k: v for k, v in result.items() if k != "history"})


def _write_optimization(
    f: h5py.File, results: list[OptimizerResult], overwrite: bool = False
) -> None:
    """Write the optimization section."""
    check_overwrite(f, overwrite, OPTIMIZATION)
    results_grp = f.require_group(OPTIMIZATION).require_group("results")
    for start in results:
        _write_optimizer_result(results_grp, start, overwrite)


def _write_profiling(
    f: h5py.File, profiles: list, overwrite: bool = False
) -> None:
    """Write the profiling section."""
    check_overwrite(f, overwrite, PROFILING)
    profiling_grp = f.require_group(PROFILING)

    for profile_id, profile in enumerate(profiles):
        profile_grp = profiling_grp.require_group(str(profile_id))
        for parameter_id, parameter_profile in enumerate(profile):
            result_grp = profile_grp.require_group(str(parameter_id))
            if parameter_profile is None:
                result_grp.attrs["IsNone"] = True
                continue
            result_grp.attrs["IsNone"] = False
            write_group(result_grp, parameter_profile, write_float_array)


def _write_sampling(
    f: h5py.File, sample_result, overwrite: bool = False
) -> None:
    """Write the sampling section."""
    check_overwrite(f, overwrite, SAMPLING)
    results_grp = f.require_group(f"{SAMPLING}/results")

    write_group(results_grp, sample_result, write_float_array)


def _has_sample(result: Result) -> bool:
    """Whether `result` holds a sampling result, else log a warning."""
    # SampleResult is only a dummy class created by the Result class
    # and always indicates the lack of a sampling result.
    if isinstance(result.sample_result, SampleResult):
        logger.warning(
            "Warning: There is no sampling_result, "
            "which you tried to save to hdf5."
        )
        return False
    return True


class ProblemHDF5Writer:
    """
    Deprecated, use :func:`pypesto.store.write_result` instead. Unlike this class, it keeps an existing problem.

    Writer of the HDF5 problem files.

    Attributes
    ----------
    storage_filename:
        HDF5 result file name
    """

    def __init__(self, storage_filename: str | Path):
        """
        Initialize writer.

        Parameters
        ----------
        storage_filename:
            HDF5 problem file name
        """
        warn_deprecated_class(self, "write_result")
        self.storage_filename = str(storage_filename)

    def write(self, problem, overwrite: bool = False):
        """Write HDF5 problem file from pyPESTO problem object."""
        # Create destination directory
        if isinstance(self.storage_filename, str):
            basedir = os.path.dirname(self.storage_filename)
            if basedir:
                os.makedirs(basedir, exist_ok=True)

        with h5py.File(self.storage_filename, "a") as f:
            _write_problem(f, problem, overwrite)


class OptimizationResultHDF5Writer:
    """
    Deprecated, use :func:`pypesto.store.write_result` instead.

    Writer of the HDF5 result files.

    Attributes
    ----------
    storage_filename:
        HDF5 result file name
    """

    def __init__(self, storage_filename: str | Path):
        """
        Initialize Writer.

        Parameters
        ----------
        storage_filename:
            HDF5 result file name
        """
        warn_deprecated_class(self, "write_result")
        self.storage_filename = str(storage_filename)

    def write(
        self,
        result: Result
        | OptimizeResult
        | OptimizerResult
        | list[OptimizerResult],
        overwrite=False,
    ):
        """Write HDF5 result file from pyPESTO result object.

        Parameters
        ----------
        result: Result to be saved.
        overwrite: Boolean, whether already existing results should be
            overwritten. This applies to the whole list of results, not only to
            individual results. See :meth:`write_optimizer_result` for
            incrementally writing a sequence of `OptimizerResult`.
        """
        Path(self.storage_filename).parent.mkdir(parents=True, exist_ok=True)

        if isinstance(result, Result):
            results = result.optimize_result.list
        elif isinstance(result, OptimizeResult):
            results = result.list
        elif isinstance(result, list):
            results = result
        elif isinstance(result, OptimizerResult):
            results = [result]
        else:
            raise ValueError(f"Unsupported type for `result`: {type(result)}.")

        with h5py.File(self.storage_filename, "a") as f:
            _write_optimization(f, results, overwrite)

    def write_optimizer_result(
        self, result: OptimizerResult, overwrite: bool = False
    ):
        """Write a single optimizer result.

        Deprecated, use :func:`pypesto.store.write_optimizer_result` instead.
        """
        write_optimizer_result(result, self.storage_filename, overwrite)


class SamplingResultHDF5Writer:
    """
    Deprecated, use :func:`pypesto.store.write_result` instead.

    Writer of the HDF5 sampling files.

    Attributes
    ----------
    storage_filename:
        HDF5 result file name
    """

    def __init__(self, storage_filename: str | Path):
        """
        Initialize Writer.

        Parameters
        ----------
        storage_filename:
            HDF5 result file name
        """
        warn_deprecated_class(self, "write_result")
        self.storage_filename = str(storage_filename)

    def write(self, result: Result, overwrite: bool = False):
        """Write HDF5 sampling file from pyPESTO result object."""
        if not _has_sample(result):
            return

        # Create destination directory
        if isinstance(self.storage_filename, str):
            basedir = os.path.dirname(self.storage_filename)
            if basedir:
                os.makedirs(basedir, exist_ok=True)

        with h5py.File(self.storage_filename, "a") as f:
            _write_sampling(f, result.sample_result, overwrite)
            f.flush()


class ProfileResultHDF5Writer:
    """
    Deprecated, use :func:`pypesto.store.write_result` instead.

    Writer of the HDF5 result files.

    Attributes
    ----------
    storage_filename:
        HDF5 result file name
    """

    def __init__(self, storage_filename: str | Path):
        """
        Initialize Writer.

        Parameters
        ----------
        storage_filename:
            HDF5 result file name
        """
        warn_deprecated_class(self, "write_result")
        self.storage_filename = str(storage_filename)

    def write(self, result: Result, overwrite: bool = False):
        """Write HDF5 result file from pyPESTO result object."""
        # Create destination directory
        if isinstance(self.storage_filename, str):
            basedir = os.path.dirname(self.storage_filename)
            if basedir:
                os.makedirs(basedir, exist_ok=True)

        with h5py.File(self.storage_filename, "a") as f:
            _write_profiling(f, result.profile_result.list, overwrite)
            f.flush()


def write_optimizer_result(
    result: OptimizerResult,
    filename: str | Path,
    overwrite: bool = False,
):
    """
    Write a single optimizer result to an HDF5 file.

    Can be called repeatedly to save a sequence of results incrementally.

    Parameters
    ----------
    result:
        The :class:`pypesto.OptimizerResult` to be saved.
    filename:
        The HDF5 filename.
    overwrite:
        Whether an existing result with the same ID is overwritten.
    """
    Path(filename).parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(filename, "a") as f:
        results_grp = f.require_group(f"{OPTIMIZATION}/results")
        _write_optimizer_result(results_grp, result, overwrite)


def write_result(
    result: Result,
    filename: str | Path,
    overwrite: bool = False,
    problem: bool = True,
    optimize: bool = False,
    profile: bool = False,
    sample: bool = False,
):
    """
    Save whole pypesto.Result to hdf5 file.

    Boolean indicators allow specifying what to save.

    Parameters
    ----------
    result:
        The :class:`pypesto.Result` object to be saved.
    filename:
        The HDF5 filename.
    overwrite:
        Whether existing result sections are overwritten. An existing
        problem is always kept.
    problem:
        Read the problem.
    optimize:
        Read the optimize result.
    profile:
        Read the profile result.
    sample:
        Read the sample result.
    """
    if not any([optimize, profile, sample]):
        optimize = True
        profile = True
        sample = True

    if problem and result.problem is None:
        raise ValueError(
            "result.problem is None; pass problem=False to save without it."
        )

    # check first, so a failing call leaves the file untouched
    check_sections(
        filename,
        [
            s
            for s, on in (
                (OPTIMIZATION, optimize),
                (PROFILING, profile),
                (SAMPLING, sample),
            )
            if on
        ],
        overwrite,
    )

    sample = sample and _has_sample(result)

    Path(filename).parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(filename, "a") as f:
        if problem:
            _write_problem(f, result.problem)
        if optimize:
            _write_optimization(f, result.optimize_result.list, overwrite)
        if profile:
            _write_profiling(f, result.profile_result.list, overwrite)
        if sample:
            _write_sampling(f, result.sample_result, overwrite)

    if hasattr(result, "variational_result"):
        logger.warning(
            "Results from variational inference are not saved in the hdf5 file. "
            "You have to save them manually."
        )
