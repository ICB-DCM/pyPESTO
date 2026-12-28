"""Convenience functions for working with HDF5 files."""

from collections.abc import Callable, Collection, Mapping
from numbers import Integral, Number, Real
from warnings import warn

import h5py
import numpy as np


def warn_deprecated_class(obj, replacement: str) -> None:
    """Warn that the HDF5 Writer/Reader class of `obj` is deprecated."""
    warn(
        f"`{type(obj).__name__}` is deprecated and will be removed in a "
        f"future release, use `{replacement}` instead.",
        DeprecationWarning,
        stacklevel=3,
    )


def write_array(f: h5py.Group, path: str, values: Collection) -> None:
    """
    Write array to hdf5.

    Parameters
    ----------
    f:
        h5py.Group  where dataset should be created
    path:
        path of the dataset to create
    values:
        array to write
    """
    if all(isinstance(x, Integral) for x in values):
        write_int_array(f, path, values)
    elif all(isinstance(x, Real) for x in values):
        write_float_array(f, path, values)
    elif all(isinstance(x, str) for x in values):
        write_string_array(f, path, values)
    else:
        f[path] = values


def write_string_array(f: h5py.Group, path: str, strings: Collection) -> None:
    """
    Write string array to hdf5.

    Parameters
    ----------
    f:
        h5py.Group where dataset should be created
    path:
        path of the dataset to create
    strings:
        list of strings to be written to f
    """
    dt = h5py.special_dtype(vlen=str)
    dset = f.create_dataset(path, (len(strings),), dtype=dt)

    if len(strings):
        dset[:] = [s.encode("utf8") for s in strings]


def write_float_array(
    f: h5py.Group, path: str, values: Collection[Number], dtype="f8"
) -> None:
    """
    Write float array to hdf5.

    Parameters
    ----------
    f:
        h5py.Group where dataset should be created
    path:
        path of the dataset to create
    values:
        array to write
    dtype:
        datatype
    """
    if path not in f:
        dset = f.create_dataset(path, (np.shape(values)), dtype=dtype)
    else:
        dset = f[path]

    if len(values):
        dset[:] = values


def write_int_array(
    f: h5py.Group, path: str, values: Collection[int], dtype="<i4"
):
    """
    Write integer array to hdf5.

    Parameters
    ----------
    f:
        h5py.Group where dataset should be created
    path:
        path of the dataset to create
    values:
        array to write
    dtype:
        datatype
    """
    dset = f.create_dataset(path, (len(values),), dtype=dtype)

    if len(values):
        dset[:] = values


def write_group(
    group: h5py.Group, values: Mapping, write: Callable = write_array
) -> None:
    """
    Write a flat mapping to hdf5.

    Arrays become datasets, ``None`` entries are skipped and everything else
    becomes an attribute.

    Parameters
    ----------
    group:
        h5py.Group where datasets and attributes should be created
    values:
        mapping to write
    write:
        function ``write(group, key, array)`` used for the arrays
    """
    for key, value in values.items():
        try:
            if isinstance(value, np.ndarray):
                write(group, key, value)
            elif value is not None:
                group.attrs[key] = value
        except Exception as e:
            raise ValueError(
                f"Error writing {key} ({value}) to {group}."
            ) from e


def read_group(group: h5py.Group) -> dict:
    """
    Read a group written by :func:`write_group` into a dict.

    Parameters
    ----------
    group:
        h5py.Group to read; attributes and datasets become entries
    """
    result = dict(group.attrs)
    result.update({key: dset[()] for key, dset in group.items()})
    return result
