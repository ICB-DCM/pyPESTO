"""Include various function to read results from hdf5 Files."""

import ast
import logging
from pathlib import Path

import h5py
import numpy as np

from ..history import Hdf5History
from ..objective import Objective, ObjectiveBase
from ..problem import Problem
from ..result import McmcPtResult, OptimizerResult, ProfilerResult, Result

logger = logging.getLogger(__name__)


def read_hdf5_profile(
    f: h5py.File,
    profile_id: str,
    parameter_id: str,
) -> "ProfilerResult":
    """Read HDF5 results per start.

    Parameters
    ----------
    f:
        The HDF5 result file
    profile_id:
        specifies the profile start that is read
        from the HDF5 file
    parameter_id:
        specifies the profile index that is read
        from the HDF5 file
    """
    result = ProfilerResult(np.empty((0, 0)), np.array([]), np.array([]))

    for profile_key in result.keys():
        if profile_key in f[f"/profiling/{profile_id}/{parameter_id}"]:
            result[profile_key] = f[
                f"/profiling/{profile_id}/{parameter_id}/{profile_key}"
            ][:]
        elif profile_key in f[f"/profiling/{profile_id}/{parameter_id}"].attrs:
            result[profile_key] = f[
                f"/profiling/{profile_id}/{parameter_id}"
            ].attrs[profile_key]
    return result


def read_hdf5_optimization(
    f: h5py.File,
    file_name: Path | str,
    opt_id: str,
    lazy: bool = False,
    with_history: bool = True,
) -> "OptimizerResult":
    """Read HDF5 results per start.

    Parameters
    ----------
    f:
        The HDF5 result file
    file_name:
        The name of the HDF5 file, needed to create HDF5History
    opt_id:
        Specifies the start that is read from the HDF5 file
    lazy:
        Whether to use lazy loading for optimizer results
    with_history:
        Whether to load the optimization history. When `lazy=False`, setting
        `with_history=False` prevents loading history objects, which can save
        memory and time. When `lazy=True`, this parameter has no effect
        since history is only loaded when accessed.
    """
    if lazy:
        from ..result import LazyOptimizerResult

        return LazyOptimizerResult(file_name, f"optimization/results/{opt_id}")

    group = f[f"/optimization/results/{opt_id}"]
    dset_ids = set(group)
    attr_ids = set(group.attrs)

    result = OptimizerResult()
    for optimization_key in result.keys():
        if (
            optimization_key == "history"
            and optimization_key in f
            and with_history
        ):
            result["history"] = Hdf5History(id=opt_id, file=file_name)
            result["history"].recover_options(file_name)
        elif optimization_key == "history" and not with_history:
            # Skip loading history
            continue
        elif optimization_key in dset_ids:
            result[optimization_key] = group[optimization_key][:]
        elif optimization_key in attr_ids:
            result[optimization_key] = group.attrs[optimization_key]
    return result


class ProblemHDF5Reader:
    """
    Reader of the HDF5 problem files written by ProblemHDF5Writer.

    Attributes
    ----------
    storage_filename:
        HDF5 problem file name
    """

    def __init__(self, storage_filename: str | Path):
        """Initialize reader.

        Parameters
        ----------
        storage_filename:
            HDF5 problem file name
        """
        self.storage_filename = storage_filename

    def read(self, objective: ObjectiveBase = None) -> Problem:
        """Read HDF5 problem file and return pyPESTO problem object.

        Parameters
        ----------
        objective:
            Objective function which is currently not saved to storage.

        Returns
        -------
        problem:
            A problem instance with all attributes read in.
        """
        # create empty problem
        if objective is None:
            objective = Objective()
            # raise warning that objective is not loaded.
            logger.debug(
                "You are loading a problem. This problem is not to be used "
                "without a separately created objective."
            )
        problem = Problem(objective, [], [])

        with h5py.File(self.storage_filename, "r") as f:
            for problem_key in f["/problem"]:
                if problem_key == "config":
                    continue
                value = f[f"/problem/{problem_key}"][:]
                if problem_key == "x_guesses_full":
                    # avoid the deprecated public setter
                    problem_key = "_x_guesses_full"
                setattr(problem, problem_key, value)
            for problem_attr in f["/problem"].attrs:
                setattr(
                    problem, problem_attr, f["/problem"].attrs[problem_attr]
                )

        # h5 uses numpy for everything; convert to lists where necessary
        problem.x_fixed_vals = [float(val) for val in problem.x_fixed_vals]
        problem.x_fixed_indices = [int(ix) for ix in problem.x_fixed_indices]
        problem.x_names = [name.decode() for name in problem.x_names]
        problem.x_scales = [scale.decode() for scale in problem.x_scales]

        return problem


class OptimizationResultHDF5Reader:
    """
    Reader of the HDF5 result files written by OptimizationResultHDF5Writer.

    Attributes
    ----------
    storage_filename:
        HDF5 result file name
    lazy:
        Whether to use lazy loading for optimizer results
    with_history:
        Whether to load the optimization history
    """

    def __init__(
        self,
        storage_filename: str | Path,
        lazy: bool = False,
        with_history: bool = True,
    ):
        """
        Initialize reader.

        Parameters
        ----------
        storage_filename:
            HDF5 result file name
        lazy:
            Whether to use lazy loading for optimizer results
        with_history:
            Whether to load the optimization history. When `lazy=False`,
            setting `with_history=False` prevents loading history objects,
            which can save memory and time. When `lazy=True`, this parameter
            has no practical effect.
        """
        self.storage_filename = storage_filename
        self.results = Result()
        self.lazy = lazy
        self.with_history = with_history

    def read(self) -> Result:
        """Read HDF5 result file and return pyPESTO result object."""
        with h5py.File(self.storage_filename, "r") as f:
            results = [
                read_hdf5_optimization(
                    f,
                    self.storage_filename,
                    opt_id,
                    lazy=self.lazy,
                    with_history=self.with_history,
                )
                for opt_id in f["/optimization/results"]
            ]
            self.results.optimize_result.append(results, sort=True)
        return self.results


class SamplingResultHDF5Reader:
    """
    Reader of the HDF5 result files written by SamplingResultHDF5Writer.

    Attributes
    ----------
    storage_filename:
        HDF5 result file name
    """

    def __init__(self, storage_filename: str | Path):
        """Initialize reader.

        Parameters
        ----------
        storage_filename:
            HDF5 result file name
        """
        self.storage_filename = storage_filename
        self.results = Result()

    def read(self) -> Result:
        """Read HDF5 result file and return pyPESTO result object."""
        sample_result = {}
        with h5py.File(self.storage_filename, "r") as f:
            for key in f["/sampling/results"]:
                sample_result[key] = f[f"/sampling/results/{key}"][:]
            for key in f["/sampling/results"].attrs:
                sample_result[key] = f["/sampling/results"].attrs[key]
        try:
            self.results.sample_result = McmcPtResult(**sample_result)
        except TypeError:
            logger.warning(
                "Warning: You tried loading a non-existent sampling result."
            )

        return self.results


class ProfileResultHDF5Reader:
    """
    Reader of the HDF5 result files written by OptimizationResultHDF5Writer.

    Attributes
    ----------
    storage_filename:
        HDF5 result file name
    """

    def __init__(self, storage_filename: str | Path):
        """
        Initialize reader.

        Parameters
        ----------
        storage_filename:
            HDF5 result file name
        """
        self.storage_filename = storage_filename
        self.results = Result()

    def read(self) -> Result:
        """Read HDF5 result file and return pyPESTO result object."""
        profiling_list = []
        with h5py.File(self.storage_filename, "r") as f:
            for profile_id in sorted(f["/profiling"], key=int):
                profiling_list.append(
                    [None for _ in f[f"/profiling/{profile_id}"]]
                )
                for parameter_id in sorted(
                    f[f"/profiling/{profile_id}"], key=int
                ):
                    if f[f"/profiling/{profile_id}/{parameter_id}"].attrs[
                        "IsNone"
                    ]:
                        continue
                    profiling_list[int(profile_id)][int(parameter_id)] = (
                        read_hdf5_profile(
                            f, profile_id=profile_id, parameter_id=parameter_id
                        )
                    )
            self.results.profile_result.list = profiling_list
        return self.results


def read_result(
    filename: Path | str,
    problem: bool = True,
    optimize: bool = False,
    profile: bool = False,
    sample: bool = False,
    lazy: bool = False,
    with_history: bool = True,
) -> Result:
    """Save the whole pypesto.Result object in an HDF5 file.

    By default, loads everything. If any of `optimize, profile, sample` is
    explicitly set to true, loads *only* this one.

    Parameters
    ----------
    filename:
        The HDF5 filename.
    problem:
        Read the problem.
    optimize:
        Read the optimize result.
    profile:
        Read the profile result.
    sample:
        Read the sample result.
    lazy:
        Whether to use lazy loading for optimizer results
    with_history:
        Whether to load the optimization history. When `lazy=False`, setting
        `with_history=False` prevents loading history objects, which can save
        memory and time. When `lazy=True`, this parameter has no
        practical effect since history is only loaded when explicitly
        accessed anyway.

    Returns
    -------
    result:
        Result object containing the results stored in HDF5 file.
    """
    if not any([optimize, profile, sample]):
        optimize = True
        profile = True
        sample = True
    result = Result()

    if problem:
        pypesto_problem_reader = ProblemHDF5Reader(filename)
        result.problem = pypesto_problem_reader.read()

    if optimize:
        pypesto_opt_reader = OptimizationResultHDF5Reader(
            filename, lazy=lazy, with_history=with_history
        )
        try:
            temp_result = pypesto_opt_reader.read()
            result.optimize_result = temp_result.optimize_result
        except KeyError:
            logger.warning(
                "Loading the optimization result failed. It is "
                "highly likely that no optimization result exists "
                f"within {filename}."
            )

    if profile:
        pypesto_profile_reader = ProfileResultHDF5Reader(filename)
        try:
            temp_result = pypesto_profile_reader.read()
            result.profile_result = temp_result.profile_result
        except KeyError:
            logger.warning(
                "Loading the profiling result failed. It is "
                "highly likely that no profiling result exists "
                f"within {filename}."
            )

    if sample:
        pypesto_sample_reader = SamplingResultHDF5Reader(filename)
        try:
            temp_result = pypesto_sample_reader.read()
            result.sample_result = temp_result.sample_result
        except KeyError:
            logger.warning(
                "Loading the sampling result failed. It is "
                "highly likely that no sampling result exists "
                f"within {filename}."
            )

    return result


def load_objective_config(filename: str | Path):
    """Load the objective information stored in f.

    Parameters
    ----------
    filename:
        The name of the file in which the information are stored.

    Returns
    -------
        A dictionary of the information, stored instead of the
        actual objective in problem.objective.
    """
    with h5py.File(filename, "r") as f:
        info_str = f["problem/config"][()].decode()
        info = ast.literal_eval(info_str)
        return info
