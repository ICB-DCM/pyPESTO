"""Auto-saving."""

import binascii
import datetime
import logging
import os
from collections.abc import Callable
from pathlib import Path

from ..result import Result
from .save_to_hdf5 import check_sections, write_result

logger = logging.getLogger(__name__)


def autosave(
    filename: Path | str | Callable | None,
    result: Result,
    store_type: str,
    overwrite: bool = False,
):
    """
    Save the result of optimization, profiling or sampling automatically.

    Parameters
    ----------
    filename:
        Either the filename to save to or "Auto", in which case it will
        automatically generate a file named
        `YYYY_MM_DD_HH_MM_SS_{type}_result_<random>.h5`.
        A method can also be provided. All input to the autosave method will
        be passed to the filename method. The output should be the filename
        (`str`).
    result:
        The result to be saved.
    store_type:
        Either `optimize`, `sample` or `profile`. Depending on the
        method the function is called in.
    overwrite:
        Whether to overwrite the currently existing results.
    """
    if filename is None:
        return

    if isinstance(filename, Path):
        filename = str(filename)

    if filename == "Auto":
        filename = default_filename
    if not isinstance(filename, str):
        filename = filename(
            result=result,
            store_type=store_type,
            overwrite=overwrite,
        )
    # set the type to True and pass it on to write_result
    to_save = {store_type: True}
    try:
        write_result(
            result=result, overwrite=overwrite, filename=filename, **to_save
        )
    except Exception as e:
        # never lose a finished computation to a failed save
        fallback = default_filename(store_type=store_type)
        logger.warning(
            f"Saving the {store_type} result to {filename} failed ({e!r}). "
            f"Saving it to {fallback} instead."
        )
        try:
            write_result(result=result, filename=fallback, **to_save)
        except Exception:
            logger.exception(
                f"Saving to {fallback} failed too; the {store_type} result "
                "is only kept in memory."
            )


def check_autosave(
    filename: Path | str | Callable | None,
    section: str,
    overwrite: bool = False,
):
    """Raise before a run if the result section is already in the file."""
    if isinstance(filename, (str, Path)) and filename != "Auto":
        check_sections(filename, [section], overwrite)


def default_filename(**kwargs) -> str:
    """Create a filename when results will be autosaved.

    See :func:`autosave` for additional information.
    """
    time = datetime.datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
    filename = (
        time + f"_{kwargs['store_type']}_result_"
        f"{binascii.b2a_hex(os.urandom(8)).decode()}.h5"
    )
    return filename
