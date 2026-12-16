"""Utility functions for :py:func:`pypesto.optimize.minimize`."""

import contextlib
import logging
import os
from collections.abc import Iterable
from pathlib import Path

import h5py
import numpy as np

from .. import C
from ..engine import Engine, SingleCoreEngine
from ..history import (
    CsvHistoryTemplateError,
    Hdf5History,
    HistoryOptions,
    HistoryTypeError,
)
from ..history.util import fill_id_template, is_id_template
from ..result import Result
from .optimizer import OptimizerResult

logger = logging.getLogger(__name__)


def preprocess_hdf5_history(
    history_options: HistoryOptions,
    engine: Engine,
):
    """Create a folder for partial HDF5 files if parallelization is used.

    This is because single hdf5 file access is not thread-safe.

    Parameters
    ----------
    engine:
        The Engine which is used in the optimization.
    history_options:
        The HistoryOptions used in the optimization.

    Returns
    -------
    history_requires_postprocessing:
        Whether history storage post-processing is required.
    """
    storage_file = history_options.storage_file

    # nothing to do if no history stored
    if storage_file is None:
        return False

    # extract storage type
    path = Path(storage_file)

    # nothing to do if csv history and correctly set
    if path.suffix[1:] in C.SUFFIXES_CSV:
        if not is_id_template(storage_file):
            raise CsvHistoryTemplateError(storage_file)
        return False

    # assuming hdf5 history henceforth
    if path.suffix[1:] not in C.SUFFIXES_HDF5:
        raise HistoryTypeError(path.suffix)

    # nothing to do if no parallelization
    if isinstance(engine, SingleCoreEngine):
        return False

    # create directory with same name as original file stem
    if "{id}" in path.stem:
        template_path = (
            path.parent
            / path.stem.replace("{id}", "")
            / (path.stem + path.suffix)
        )
    else:
        template_path = (
            path.parent / path.stem / (path.stem + "_{id}" + path.suffix)
        )
    template_path.parent.mkdir(parents=True, exist_ok=True)
    # set history file to template path
    history_options.storage_file = str(template_path)

    return True


def check_hdf5_history_ids_unused(
    history_options: HistoryOptions,
    engine: Engine,
    ids: Iterable[str],
) -> None:
    """Raise if an HDF5 history file already holds a history of one of `ids`.

    With parallelization the per-start files are created later, so the
    combined file is checked.

    Parameters
    ----------
    history_options:
        The HistoryOptions used in the optimization.
    engine:
        The Engine which is used in the optimization.
    ids:
        The ids of the starts.
    """
    storage_file = history_options.storage_file
    if storage_file is None or (
        Path(storage_file).suffix[1:] not in C.SUFFIXES_HDF5
    ):
        return
    parallel = not isinstance(engine, SingleCoreEngine)
    for id_ in ids:
        file = Path(
            fill_id_template(storage_file, "" if parallel else str(id_))
        )
        if not (file.is_file() and h5py.is_hdf5(file)):
            continue
        with h5py.File(file, "r") as f:
            if f"history/{id_}" in f:
                raise ValueError(
                    f"The history file {file} already holds a history for "
                    f"id {id_}. Use other ids or another storage file."
                )


def postprocess_hdf5_history(
    ret: list[OptimizerResult],
    storage_file: str,
) -> None:
    """Copy the per-start history files into `storage_file`.

    Other content of `storage_file` is kept. On failure the per-start files
    are kept and a warning is logged.

    Parameters
    ----------
    ret:
        The result iterable returned by the optimization.
    storage_file:
        The filename of the hdf5 file in which the histories
        are to be gathered.
    """
    storage_file = fill_id_template(storage_file, "")
    histories = [
        r["history"] for r in ret if isinstance(r.get("history"), Hdf5History)
    ]
    parts = {h.file for h in histories}
    try:
        with h5py.File(storage_file, mode="a") as f:
            history_group = f.require_group("history")
            for h in histories:
                with h5py.File(h.file, mode="r") as part:
                    # start failed before its first evaluation
                    if f"history/{h.id}" not in part:
                        continue
                    part.copy(f"history/{h.id}", history_group, name=str(h.id))
        # read back through the regular reader
        for h in histories:
            if Hdf5History(h.id, storage_file).n_fval != h.n_fval:
                raise ValueError(f"Copied history {h.id} differs.")
    except Exception as e:
        folders = sorted({str(Path(p).parent) for p in parts})
        logger.warning(
            f"Combining the history files into {storage_file} failed ({e!r}); "
            f"it may be partly updated. The files of the single starts are "
            f"kept in {folders}."
        )
        return

    for h in histories:
        h.file = storage_file
    for part in parts:
        with contextlib.suppress(OSError):
            Path(part).unlink()
        # only removes the folder if nothing else is in it
        with contextlib.suppress(OSError):
            Path(part).parent.rmdir()


def bound_n_starts_from_env(n_starts: int):
    """Bound number of optimization starts from environment variable.

    Uses environment variable `PYPESTO_MAX_N_STARTS`.
    This is used to speed up testing, while in application it should not
    be used.

    Parameters
    ----------
    n_starts: Number of starts desired.

    Returns
    -------
    n_starts_new:
        The original number of starts, or the minimum with the environment
        variable, if exists.
    """
    if C.PYPESTO_MAX_N_STARTS not in os.environ:
        return n_starts
    n_starts_new = min(n_starts, int(os.environ[C.PYPESTO_MAX_N_STARTS]))

    logger.info(
        f"Bounding number of samples from {n_starts} to {n_starts_new} via "
        f"environment variable {C.PYPESTO_MAX_N_STARTS}"
    )

    return n_starts_new


def assign_ids(
    n_starts: int,
    ids: Iterable[str] = None,
    result: Result = None,
) -> Iterable[str]:
    """
    Assign ids to starts.

    ids:
        Ids assigned to the startpoints.
    result:
        A result object to append the optimization results to. For example,
        one might append more runs to a previous optimization. Assign only
        unique ids.
    n_starts:
        Number of starts of the optimizer.
    """
    used_ids = set()
    n_used = 0
    if result is not None:
        used_ids = set(result.optimize_result.id)
        n_used = len(used_ids)
    if ids is None:
        i = 0
        ids = [str(j) for j in range(0, n_starts)]
        while not used_ids.isdisjoint(ids):
            i += 1
            ids = [str(j) for j in range(n_used * i, n_used * i + n_starts)]
    if len(ids) != n_starts:
        raise AssertionError("Number of starts and ids must coincide.")
    if not used_ids.isdisjoint(ids):
        raise AssertionError(
            "Manually assigned ids must differ from existing ones."
        )
    return ids


def check_finite_bounds(lb, ub):
    """Raise if bounds are not finite."""
    if not np.isfinite(lb).all() or not np.isfinite(ub).all():
        raise ValueError(
            "Selected optimizer cannot work with unconstrained "
            "optimization problems."
        )
