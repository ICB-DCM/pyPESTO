import os
import pickle
import unittest
from pathlib import Path

import numpy as np
import pytest

from pypesto.history import Hdf5History, OptimizerHistory
from pypesto.optimize.load import fill_result_from_history
from pypesto.result import (
    LazyOptimizerResult,
    OptimizeResult,
    OptimizerResult,
    Result,
)
from pypesto.store import read_result, write_result

from ..visualize import create_optimization_result


class TestLazyOptimizerResult(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Create a temporary HDF5 file with sample data
        cls.filename = "test_optimization_results.h5"
        cls.result = create_optimization_result()

        write_result(cls.result, cls.filename, overwrite=True)

    @classmethod
    def tearDownClass(cls):
        # Remove the temporary file after tests
        if os.path.exists(cls.filename):
            os.remove(cls.filename)

    def setUp(self):
        # Load the results lazily for each test
        self.lazy_results = read_result(
            self.filename, optimize=True, lazy=True
        ).optimize_result.list

    def test_attribute_access(self):
        # Test accessing attributes
        for lazy_result in self.lazy_results:
            np.testing.assert_array_equal(lazy_result.x, lazy_result["x"])

    def test_read_result_lazy(self):
        # Test reading results using the lazy loading option
        result = read_result(self.filename, optimize=True, lazy=True)
        self.assertIsInstance(result, Result)
        self.assertTrue(result.optimize_result)

        # Check if the optimize results are instances of LazyOptimizerResult
        for opt_result in result.optimize_result:
            self.assertIsInstance(opt_result, LazyOptimizerResult)

    def test_read_result_non_lazy(self):
        # Test reading results without using the lazy loading option
        result = read_result(self.filename, optimize=True, lazy=False)
        self.assertIsInstance(result, Result)
        self.assertTrue(result.optimize_result)

        # Check if the optimize results are instances of OptimizerResult
        for opt_result in result.optimize_result:
            self.assertIsInstance(opt_result, OptimizerResult)
            self.assertNotIsInstance(opt_result, LazyOptimizerResult)

    def test_access(self):
        # Test access for LazyOptimizerResult
        for lazy_result in self.lazy_results:
            # Test direct access
            x_dict = lazy_result["x"]
            x_attr = lazy_result.x
            np.testing.assert_array_equal(x_dict, x_attr)

            fval_dict = lazy_result["fval"]
            fval_attr = lazy_result.fval
            self.assertEqual(fval_dict, fval_attr)

            id_dict = lazy_result["id"]
            id_attr = lazy_result.id
            self.assertEqual(id_dict, id_attr)

    def test_dict_access_consistency(self):
        # Compare lazy and non-lazy results for consistency
        lazy_result = read_result(self.filename, optimize=True, lazy=True)
        non_lazy_result = read_result(self.filename, optimize=True, lazy=False)

        # Test that both support the same access pattern
        for i in range(len(lazy_result.optimize_result)):
            lazy_x = lazy_result.optimize_result.list[i]["x"]
            non_lazy_x = non_lazy_result.optimize_result.list[i]["x"]
            np.testing.assert_array_equal(lazy_x, non_lazy_x)

            lazy_fval = lazy_result.optimize_result.list[i]["fval"]
            non_lazy_fval = non_lazy_result.optimize_result.list[i]["fval"]
            self.assertEqual(lazy_fval, non_lazy_fval)


V08_FILES = Path(__file__).parent / "v08_files"


@pytest.fixture
def lazy_and_eager(tmp_path):
    """The same saved result, read lazily and eagerly."""
    filename = tmp_path / "result.h5"
    result = create_optimization_result()
    for optimizer_result in result.optimize_result:
        optimizer_result.time = 1.0
    write_result(result, filename)
    return tuple(
        read_result(filename, optimize=True, lazy=lazy).optimize_result.list[0]
        for lazy in (True, False)
    )


def test_history_attached():
    lazy, eager = (
        read_result(
            V08_FILES / "result_with_history.h5", optimize=True, lazy=lazy
        ).optimize_result.list[0]
        for lazy in (True, False)
    )
    assert isinstance(lazy["history"], Hdf5History)
    assert lazy.history is lazy["history"]
    assert len(lazy.history) == len(eager.history)


def test_none_fields(lazy_and_eager):
    lazy, _ = lazy_and_eager
    assert lazy.hess is None
    assert lazy["res"] is None
    assert lazy.summary()
    assert lazy.pop("res") is None


def test_dict_methods(lazy_and_eager):
    lazy, eager = lazy_and_eager
    np.testing.assert_array_equal(
        pickle.loads(pickle.dumps(lazy)).x,  # noqa: S301
        eager.x,
    )
    assert list(lazy) == list(eager)
    for key, value in eager.items():
        if key == "history":
            continue
        np.testing.assert_array_equal(lazy.get(key), value)
        np.testing.assert_array_equal(dict(lazy)[key], value)
    assert [k for k, _ in lazy.items()] == list(eager)
    assert len(list(lazy.values())) == len(eager)
    assert lazy.get("not_a_key", 5) == 5


def test_assignment(lazy_and_eager):
    lazy, _ = lazy_and_eager
    lazy.fval = -1.0
    assert lazy.fval == lazy["fval"] == lazy.get("fval") == -1.0
    lazy["x"] = np.zeros(2)
    np.testing.assert_array_equal(lazy.x, np.zeros(2))


def test_fill_result_from_history_on_lazy_result():
    lazy = read_result(
        V08_FILES / "result_with_history.h5", optimize=True, lazy=True
    ).optimize_result.list[0]
    history = lazy.history
    optimizer_history = OptimizerHistory(
        history=history,
        x0=history.get_x_trace(0),
        lb=-np.inf,
        ub=np.inf,
        generate_from_history=True,
    )
    fill_result_from_history(lazy, optimizer_history)
    assert lazy.fval == lazy["fval"] == optimizer_history.fval_min


def test_each_field_is_read_on_first_access_only():
    read = []

    def read_field(key):
        read.append(key)
        return key if key == "id" else 1.0

    results = [LazyOptimizerResult(read_field) for _ in range(2)]
    OptimizeResult().append(results, sort=True)
    assert set(read) <= {"id", "fval"}
    assert "x" not in read
    read.clear()
    _ = results[0].x
    _ = results[0].x
    assert read == ["x"]
