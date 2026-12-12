"""Test the sbmlsim-core interface."""

import copy
import logging
import pickle

import benchmark_models_petab as models
import numpy as np
import petab.v1 as petab
import pytest
from petab import v2

import pypesto
import pypesto.optimize
import pypesto.petab
from pypesto.C import MODE_RES
from pypesto.objective.sbmlsim import (
    SbmlsimInnerCalculator,
    SbmlsimObjective,
    petab_files,
)
from pypesto.petab.objective_creator import SbmlsimObjectiveCreator

sbmlsim_core = pytest.importorskip("sbmlsim_core")
petabtests = pytest.importorskip("petabtests")

logger = logging.getLogger(__name__)

RTOL = 1e-10
ATOL = 1e-12


def derivative_of_scale(scale: str, p: float) -> float:
    """The derivative of a parameter on `scale` in its linear value `p`."""
    if scale == "log":
        return 1 / p
    if scale == "log10":
        return 1 / (p * np.log(10))
    return 1.0


def sbmlsim_objective(problem: pypesto.Problem) -> SbmlsimObjective:
    """Get the sbmlsim-core objective of a problem, without its priors."""
    for objective in getattr(
        problem.objective, "_objectives", [problem.objective]
    ):
        if isinstance(objective, SbmlsimObjective):
            return objective
    raise AssertionError("The problem has no sbmlsim-core objective.")


@pytest.mark.parametrize(
    "case, version",
    [
        (case, version)
        for version in ("v1.0.0", "v2.0.0")
        for case in petabtests.get_cases(format_="sbml", version=version)
    ],
)
# the conversion of a v1 case with a log10-transformed observable says how it
# converts it
@pytest.mark.filterwarnings(
    "ignore:PEtab v2 does not support log10-transformed observables"
)
def test_petab_case(case, version):
    """The log-likelihood of every case of the PEtab test suite."""
    case = petabtests.test_id_str(case)
    case_dir = petabtests.get_case_dir(case, "sbml", version)
    solution = petabtests.load_solution(case, format="sbml", version=version)
    yaml_file = case_dir / petabtests.problem_yaml_name(case)

    importer = pypesto.petab.PetabImporter.from_yaml(
        yaml_file, simulator_type="sbmlsim"
    )
    objective = importer.create_objective_creator(
        simulator_type="sbmlsim"
    ).create_objective(relative_tolerance=RTOL, absolute_tolerance=ATOL)
    if version == "v1.0.0":
        x = importer.petab_problem.x_nominal_scaled
    else:
        x = importer.petab_problem.x_nominal

    llh = -objective(np.asarray(x, dtype=float))
    assert petabtests.evaluate_llh(
        llh, solution[petabtests.LLH], solution[petabtests.TOL_LLH]
    ), f"Case {version}/{case}: llh {llh}, expected {solution['llh']}"


@pytest.fixture(scope="module")
def boehm():
    """The pyPESTO problem of Boehm_JProteomeRes2014 with sbmlsim-core."""
    petab_problem = petab.Problem.from_yaml(
        models.get_problem_yaml_path("Boehm_JProteomeRes2014")
    )
    importer = pypesto.petab.PetabImporter(
        petab_problem, simulator_type="sbmlsim"
    )
    problem = importer.create_problem(
        relative_tolerance=RTOL, absolute_tolerance=ATOL
    )
    x = problem.get_reduced_vector(np.asarray(petab_problem.x_nominal_scaled))
    return problem, x


def test_nominal_value(boehm):
    """The negative log-likelihood of Boehm at its nominal values."""
    problem, x = boehm
    assert problem.objective(x) == pytest.approx(138.22199, abs=1e-4)


def test_gradient_and_residuals(boehm):
    """The derivatives are the ones of the function values."""
    problem, x = boehm
    objective = problem.objective
    fval, grad, hess = objective(x, sensi_orders=(0, 1, 2))
    res, sres = objective(x, sensi_orders=(0, 1), mode=MODE_RES)

    offset = sbmlsim_objective(problem).cost_offset
    assert fval == pytest.approx(0.5 * res @ res - offset, rel=1e-12)
    assert grad == pytest.approx(sres.T @ res, rel=1e-10)
    assert hess == pytest.approx(sres.T @ sres, rel=1e-10)

    # a central difference along the gradient direction
    direction = grad / np.linalg.norm(grad)
    eps = 1e-4
    slope = (
        objective(x + eps * direction) - objective(x - eps * direction)
    ) / (2 * eps)
    assert slope == pytest.approx(grad @ direction, rel=1e-3)


def test_parameter_scales():
    """A PEtab v2 problem on another scale than the one of sbmlsim-core."""
    petab_problem = v2.Problem.from_yaml(
        petabtests.get_case_dir("0001", "sbml", "v2.0.0")
        / petabtests.problem_yaml_name("0001")
    )
    x_ids = petab_problem.x_free_ids
    # the parameters which can be on a logarithmic scale, sbmlsim-core
    # searches all of them on linear scale (their lower bound is zero)
    positive = [
        x_id
        for x_id, value in zip(
            x_ids, petab_problem.x_nominal_free, strict=True
        )
        if value > 0
    ]
    results = {}
    for scales in (
        {},
        dict.fromkeys(positive, "log10"),
        dict.fromkeys(positive, "log"),
    ):
        importer = pypesto.petab.PetabImporter(
            petab_problem, simulator_type="sbmlsim", parameter_scales=scales
        )
        problem = importer.create_problem(
            relative_tolerance=RTOL, absolute_tolerance=ATOL
        )
        values = np.asarray(petab_problem.x_nominal_free, dtype=float)
        x = np.array(
            [
                petab.scale(value, scales.get(x_id, "lin"))
                for x_id, value in zip(x_ids, values, strict=True)
            ]
        )
        fval, grad = problem.objective(x, sensi_orders=(0, 1))
        # back to linear scale by the chain rule
        dx_dp = np.array(
            [
                derivative_of_scale(scales.get(x_id, "lin"), p)
                for x_id, p in zip(x_ids, values, strict=True)
            ]
        )
        results[tuple(scales.values())] = (fval, grad * dx_dp)
    (fval_lin, grad_lin), *others = results.values()
    for fval, grad in others:
        assert fval == pytest.approx(fval_lin, rel=1e-12)
        assert grad == pytest.approx(grad_lin, rel=1e-8)


def test_finite_differences(boehm):
    """The gradients of finite differences approximate the sensitivities.

    The central differences are exact to the square of their step, the
    forward differences only to their step, which is the size of the
    gradient close to an optimum.
    """
    problem, x = boehm
    grad = problem.objective(x, sensi_orders=(1,))
    importer = pypesto.petab.PetabImporter(
        petab.Problem.from_yaml(
            models.get_problem_yaml_path("Boehm_JProteomeRes2014")
        ),
        simulator_type="sbmlsim",
    )
    errors = {}
    for jacobian in ("central_differences", "difference_quotient"):
        differences = importer.create_problem(
            jacobian=jacobian, relative_tolerance=RTOL, absolute_tolerance=ATOL
        )
        objective = sbmlsim_objective(differences)
        assert objective.fit_problem.jacobian_of == jacobian
        grad_differences = differences.objective(x, sensi_orders=(1,))
        errors[jacobian] = np.abs(grad_differences - grad).max()

    # relative to the largest entry, as some entries are close to zero
    scale = np.abs(grad).max()
    assert errors["central_differences"] < 1e-2 * scale
    assert errors["central_differences"] < errors["difference_quotient"] / 50


def test_sensitivities_across_events_and_discontinuities():
    """The sensitivities of a model with discontinuities are its gradient.

    Weber_BMC2015 switches its inputs on with a ``piecewise`` of the time,
    after a pre-equilibration: its gradient agrees with the central
    differences of the objective function.
    """
    importer = pypesto.petab.PetabImporter(
        petab.Problem.from_yaml(models.get_problem_yaml_path("Weber_BMC2015")),
        simulator_type="sbmlsim",
    )
    gradients = {}
    for jacobian in ("sensitivities", "central_differences"):
        problem = importer.create_problem(
            jacobian=jacobian, relative_tolerance=RTOL, absolute_tolerance=ATOL
        )
        assert sbmlsim_objective(problem).fit_problem.jacobian_of == jacobian
        x = problem.get_reduced_vector(
            np.asarray(importer.petab_problem.x_nominal_scaled)
        )
        gradients[jacobian] = problem.objective(x, sensi_orders=(1,))

    grad = gradients["sensitivities"]
    error = np.abs(gradients["central_differences"] - grad).max()
    assert error < 1e-2 * np.abs(grad).max()


DELAY_MODEL = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="delayed">
    <listOfParameters>
      <parameter id="x" value="1" constant="false"/>
      <parameter id="k" value="0.5" constant="true"/>
    </listOfParameters>
    <listOfRules>
      <rateRule variable="x"><math xmlns="http://www.w3.org/1998/Math/MathML">
        <apply><times/><cn>-1</cn><ci>k</ci><apply>
          <csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/delay">delay</csymbol>
          <ci>x</ci><cn>1</cn></apply></apply></math></rateRule>
    </listOfRules>
  </model>
</sbml>"""


def delay_files() -> dict[str, bytes]:
    """A PEtab v2 problem of x' = -k x(t - 1), a delay."""
    return {
        **blowup_files(),
        "problem.yaml": (
            b"format_version: 2.0.0\n"
            b"parameter_files: [parameters.tsv]\n"
            b"model_files:\n  delayed: {location: model.xml, language: sbml}\n"
            b"observable_files: [observables.tsv]\n"
            b"measurement_files: [measurements.tsv]\n"
        ),
        "model.xml": DELAY_MODEL.encode(),
        "measurements.tsv": (
            b"observableId\ttime\tmeasurement\nobs_x\t1\t0.6\nobs_x\t3\t0.2\n"
        ),
    }


def test_finite_differences_where_sensitivities_are_refused(caplog):
    """A model with a delay has derivatives of central differences."""
    with caplog.at_level(logging.WARNING):
        objective = SbmlsimObjective(
            delay_files(), "problem.yaml", x_scales=["lin"]
        )
    assert objective.fit_problem.jacobian_of == "central_differences"
    assert any("sensitivities" in r.getMessage() for r in caplog.records)
    with pytest.raises(Exception, match="sensitivities"):
        SbmlsimObjective(
            delay_files(),
            "problem.yaml",
            x_scales=["lin"],
            jacobian="sensitivities",
        )

    # the central differences approximate the derivative of the objective
    x = np.array([0.5])
    grad = objective(x, sensi_orders=(1,))
    h = 1e-5
    fd = (objective(x + h) - objective(x - h)) / (2 * h)
    assert grad == pytest.approx(fd, rel=1e-4)

    # the output sensitivities of a predictor are central differences too
    from pypesto.predict import SbmlsimPredictor

    predictor = SbmlsimPredictor(objective)
    (condition,) = predictor(x, sensi_orders=(0, 1)).conditions
    outputs = [
        predictor(x + sign * h).conditions[0].output for sign in (1, -1)
    ]
    np.testing.assert_allclose(
        condition.output_sensi[:, 0, :],
        (outputs[0] - outputs[1]) / (2 * h),
        rtol=1e-4,
    )

    # a pickled copy builds the differences right away, without a warning
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        unpickled = pickle.loads(pickle.dumps(objective))  # noqa: S301
    assert unpickled.fit_problem.jacobian_of == "central_differences"
    assert not caplog.records


def test_copy_and_pickle(boehm):
    """Copies share the compiled problem, pickles compile it again."""
    problem, x = boehm
    objective = sbmlsim_objective(problem)

    copied = copy.deepcopy(objective)
    assert copied.fit_problem is objective.fit_problem
    assert copied(x) == objective(x)
    assert objective.__deepcopy__().fit_problem is objective.fit_problem

    unpickled = pickle.loads(pickle.dumps(objective))  # noqa: S301
    assert unpickled.fit_problem is not objective.fit_problem
    assert unpickled(x) == objective(x)


BLOWUP_MODEL = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="blowup">
    <listOfParameters>
      <parameter id="x" value="1" constant="false"/>
      <parameter id="k" value="0.1" constant="true"/>
    </listOfParameters>
    <listOfRules>
      <rateRule variable="x"><math xmlns="http://www.w3.org/1998/Math/MathML">
        <apply><times/><ci>k</ci><ci>x</ci><ci>x</ci></apply></math></rateRule>
    </listOfRules>
  </model>
</sbml>"""


def blowup_files() -> dict[str, bytes]:
    """A PEtab v2 problem of x' = k x^2, which explodes at t = 1/k."""
    return {
        "problem.yaml": (
            b"format_version: 2.0.0\n"
            b"parameter_files: [parameters.tsv]\n"
            b"model_files:\n  blowup: {location: model.xml, language: sbml}\n"
            b"observable_files: [observables.tsv]\n"
            b"measurement_files: [measurements.tsv]\n"
        ),
        "model.xml": BLOWUP_MODEL.encode(),
        "observables.tsv": (
            b"observableId\tobservableFormula\tnoiseFormula\nobs_x\tx\t0.1\n"
        ),
        "measurements.tsv": (
            b"observableId\ttime\tmeasurement\nobs_x\t1\t1.1\nobs_x\t5\t1.5\n"
        ),
        "parameters.tsv": (
            b"parameterId\tlowerBound\tupperBound\tnominalValue\testimate\n"
            b"k\t0.01\t10\t0.1\ttrue\n"
        ),
    }


def test_failed_simulation():
    """A failed integration is an infinite function value."""
    objective = SbmlsimObjective(
        blowup_files(), "problem.yaml", x_scales=["lin"]
    )
    fval, grad = objective(np.array([0.1]), sensi_orders=(0, 1))
    assert np.isfinite(fval)
    assert np.all(np.isfinite(grad))

    # the solution explodes at t = 1 / k = 0.5, before the measurement at 5
    fval, grad = objective(np.array([2.0]), sensi_orders=(0, 1))
    assert fval == np.inf
    assert np.all(np.isnan(grad))
    res = objective(np.array([2.0]), sensi_orders=(0,), mode=MODE_RES)
    assert np.all(np.isnan(res))


DECAY_MODEL = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="decay">
    <listOfParameters>
      <parameter id="x" value="1" constant="false"/>
      <parameter id="k" value="0.5" constant="true"/>
    </listOfParameters>
    <listOfRules>
      <rateRule variable="x"><math xmlns="http://www.w3.org/1998/Math/MathML">
        <apply><times/><cn>-1</cn><ci>k</ci><ci>x</ci></apply></math></rateRule>
    </listOfRules>
  </model>
</sbml>"""


def decay_files() -> dict[str, bytes]:
    """A PEtab v2 problem of x' = -k x, x(0) = 1 or 2 in two experiments.

    Two observables, ``x`` and ``2 x``, which the experiments measure at
    different times, so not every observable is measured at every time of
    an experiment.
    """
    return {
        "problem.yaml": (
            b"format_version: 2.0.0\n"
            b"parameter_files: [parameters.tsv]\n"
            b"model_files:\n  decay: {location: model.xml, language: sbml}\n"
            b"observable_files: [observables.tsv]\n"
            b"measurement_files: [measurements.tsv]\n"
            b"condition_files: [conditions.tsv]\n"
            b"experiment_files: [experiments.tsv]\n"
        ),
        "model.xml": DECAY_MODEL.encode(),
        "observables.tsv": (
            b"observableId\tobservableFormula\tnoiseFormula\n"
            b"obs_x\tx\t0.1\n"
            b"obs_2x\t2 * x\t0.2\n"
        ),
        "conditions.tsv": (
            b"conditionId\ttargetId\ttargetValue\nlow\tx\t1\nhigh\tx\t2\n"
        ),
        "experiments.tsv": (
            b"experimentId\ttime\tconditionId\n"
            b"e_low\t0\tlow\n"
            b"e_high\t0\thigh\n"
        ),
        "measurements.tsv": (
            b"observableId\texperimentId\ttime\tmeasurement\n"
            b"obs_x\te_low\t1\t0.6\n"
            b"obs_x\te_low\t2\t0.4\n"
            b"obs_2x\te_low\t2\t0.7\n"
            b"obs_x\te_high\t1\t1.2\n"
            b"obs_2x\te_high\t3\t0.9\n"
        ),
        "parameters.tsv": (
            b"parameterId\tlowerBound\tupperBound\tnominalValue\testimate\n"
            b"k\t0.01\t10\t0.5\ttrue\n"
        ),
    }


def decay_objective() -> SbmlsimObjective:
    """The objective of :func:`decay_files`, on linear scale."""
    return SbmlsimObjective(
        decay_files(),
        "problem.yaml",
        x_scales=["lin"],
        relative_tolerance=RTOL,
        absolute_tolerance=ATOL,
    )


def normal_llh(measurement: float, simulation: float, sigma: float) -> float:
    """The log density of a normal noise."""
    return (
        -0.5 * np.log(2 * np.pi * sigma**2)
        - 0.5 * ((measurement - simulation) / sigma) ** 2
    )


def test_predictor():
    """The predictions of the experiments of a problem are its solution."""
    from pypesto.predict import SbmlsimPredictor

    k = 0.7
    predictor = SbmlsimPredictor(decay_objective())
    assert predictor.x_names == ["k"]
    assert predictor.output_ids == ["obs_x", "obs_2x"]
    assert predictor.condition_ids == ["e_low", "e_high"]

    prediction = predictor(
        np.array([k]),
        sensi_orders=(0, 1),
        include_llh_weights=True,
        include_sigmay=True,
    )
    assert prediction.condition_ids == ["e_low", "e_high"]
    low, high = prediction.conditions

    def x(x0, t):
        return x0 * np.exp(-k * t)

    def dx_dk(x0, t):
        return -t * x0 * np.exp(-k * t)

    nan = np.nan
    # an observable at a time at which its experiment does not measure it
    # is not simulated
    np.testing.assert_array_equal(low.timepoints, [1.0, 2.0])
    np.testing.assert_allclose(
        low.output, [[x(1, 1), nan], [x(1, 2), 2 * x(1, 2)]], rtol=1e-8
    )
    np.testing.assert_array_equal(high.timepoints, [1.0, 3.0])
    np.testing.assert_allclose(
        high.output, [[x(2, 1), nan], [nan, 2 * x(2, 3)]], rtol=1e-8
    )
    assert low.output_ids == ["obs_x", "obs_2x"]
    assert low.x_names == ["k"]

    # the forward sensitivities of the outputs
    assert low.output_sensi.shape == (2, 1, 2)
    np.testing.assert_allclose(
        low.output_sensi[:, 0, :],
        [[dx_dk(1, 1), nan], [dx_dk(1, 2), 2 * dx_dk(1, 2)]],
        rtol=1e-7,
    )
    np.testing.assert_allclose(
        high.output_sensi[:, 0, :],
        [[dx_dk(2, 1), nan], [nan, 2 * dx_dk(2, 3)]],
        rtol=1e-7,
    )

    # the log-likelihood of every experiment, and the noise of its outputs
    assert low.output_weight == pytest.approx(
        normal_llh(0.6, x(1, 1), 0.1)
        + normal_llh(0.4, x(1, 2), 0.1)
        + normal_llh(0.7, 2 * x(1, 2), 0.2),
        abs=1e-6,
    )
    assert high.output_weight == pytest.approx(
        normal_llh(1.2, x(2, 1), 0.1) + normal_llh(0.9, 2 * x(2, 3), 0.2),
        abs=1e-6,
    )
    np.testing.assert_array_equal(low.output_sigmay, [[0.1, nan], [0.1, 0.2]])

    # without sensitivities, weights and noise
    plain = predictor(np.array([k])).conditions[0]
    assert plain.output_sensi is None
    assert plain.output_weight is None
    assert plain.output_sigmay is None
    only_sensi = predictor(np.array([k]), sensi_orders=(1,)).conditions[0]
    assert only_sensi.output is None
    assert only_sensi.output_sensi is not None


def test_predictor_outputs_and_conditions(tmp_path):
    """The outputs and the conditions a predictor is asked for."""
    from pypesto.predict import SbmlsimPredictor

    objective = decay_objective()
    predictor = SbmlsimPredictor(
        objective, output_ids=["obs_2x"], condition_ids=["low", "high"]
    )
    prediction = predictor(np.array([0.5]))
    assert prediction.condition_ids == ["low", "high"]
    low, high = prediction.conditions
    # the timepoints are the ones of every measurement of the experiment
    np.testing.assert_array_equal(low.timepoints, [1.0, 2.0])
    assert np.isnan(low.output[0, 0])
    assert low.output[1, 0] == pytest.approx(2 * np.exp(-1.0), rel=1e-8)
    assert high.output.shape == (2, 1)

    predictor_all = SbmlsimPredictor(objective)
    with pytest.raises(ValueError, match="no observable"):
        SbmlsimPredictor(objective, output_ids=["unknown"])
    with pytest.raises(ValueError, match="2 experiments"):
        SbmlsimPredictor(objective, condition_ids=["only one"])
    with pytest.raises(ValueError, match="sensitivity orders"):
        predictor(np.array([0.5]), sensi_orders=(2,))

    # the predictor of a new objective of a PEtab problem
    for name, content in decay_files().items():
        (tmp_path / name).write_bytes(content)
    created = SbmlsimObjectiveCreator(
        v2.Problem.from_yaml(tmp_path / "problem.yaml")
    ).create_predictor()
    for got, expected in zip(
        created(np.array([0.5])).conditions,
        predictor_all(np.array([0.5])).conditions,
        strict=True,
    ):
        # the default tolerances of sbmlsim-core
        np.testing.assert_allclose(got.output, expected.output, rtol=1e-6)

    # the prediction written to files
    predictor(np.array([0.5]), output_file=str(tmp_path / "csv"))
    assert sorted(path.name for path in (tmp_path / "csv").iterdir()) == [
        "csv_0.csv",
        "csv_1.csv",
    ]
    predictor(
        np.array([0.5]),
        output_file=str(tmp_path / "prediction.h5"),
        output_format="h5",
    )
    assert (tmp_path / "prediction.h5").exists()
    with pytest.raises(ValueError, match="unknown format"):
        predictor(
            np.array([0.5]),
            output_file=str(tmp_path / "prediction.txt"),
            output_format="txt",
        )


def test_predictor_of_boehm(boehm):
    """A predictor of a problem with fixed parameters and no experiments."""
    from pypesto.predict import SbmlsimPredictor

    problem, x = boehm
    objective = sbmlsim_objective(problem)
    predictor = SbmlsimObjectiveCreator(
        petab.Problem.from_yaml(
            models.get_problem_yaml_path("Boehm_JProteomeRes2014")
        )
    ).create_predictor(objective=objective)
    assert isinstance(predictor, SbmlsimPredictor)
    # the free parameters of the problem, as the ones of an AmiciPredictor
    assert problem.x_fixed_indices
    assert predictor.x_names == [
        problem.x_names[i] for i in problem.x_free_indices
    ]
    assert predictor.condition_ids == ["condition_0"]

    prediction = predictor(x, sensi_orders=(0, 1), include_llh_weights=True)
    (condition,) = prediction.conditions
    assert condition.x_names == predictor.x_names
    assert condition.output_sensi.shape[1] == x.size
    # a run with sensitivities takes the steps its error test needs, so its
    # states are the ones of a run without them to the tolerances
    assert condition.output_weight == pytest.approx(
        objective.simulate(problem.get_full_vector(x))["llh"], rel=1e-9
    )
    # along the gradient of the objective, the sensitivities are the slope of
    # the outputs
    direction = problem.objective(x, sensi_orders=(1,))
    direction /= np.linalg.norm(direction)
    eps = 1e-4
    forward = predictor(x + eps * direction).conditions[0].output
    backward = predictor(x - eps * direction).conditions[0].output
    slope = (forward - backward) / (2 * eps)
    np.testing.assert_allclose(
        np.einsum("tpo,p->to", condition.output_sensi, direction),
        slope,
        rtol=1e-4,
        atol=1e-6 * np.abs(slope).max(),
    )


def test_ensemble_prediction():
    """An ensemble predicts with a SbmlsimPredictor."""
    from pypesto.ensemble import Ensemble
    from pypesto.predict import SbmlsimPredictor

    predictor = SbmlsimPredictor(decay_objective())
    ensemble = Ensemble(x_vectors=np.array([[0.4, 0.5, 0.6]]), x_names=["k"])
    prediction = ensemble.predict(
        predictor,
        prediction_id="decay",
        include_llh_weights=True,
        progress_bar=False,
    )
    assert len(prediction.prediction_results) == 3
    summary = prediction.compute_summary(weighting=True)
    mean = summary["mean"].conditions[0].output
    outputs = np.stack(
        [
            result.conditions[0].output
            for result in prediction.prediction_results
        ],
        axis=-1,
    )
    weights = np.exp(
        [
            result.conditions[0].output_weight
            for result in prediction.prediction_results
        ]
    )
    np.testing.assert_allclose(
        mean, np.average(outputs, axis=-1, weights=weights)
    )


def test_objective_arguments():
    """The arguments of an objective are checked, and default to PEtab."""
    objective = SbmlsimObjective(decay_files(), "problem.yaml")
    # the parameters and the scales of the PEtab problem
    assert objective.x_ids == ["k"]
    assert objective.x_scales == list(objective.fit_problem.scales)
    # parameters without scales are on linear scale
    assert SbmlsimObjective(
        decay_files(), "problem.yaml", x_ids=["k"]
    ).x_scales == ["lin"]
    assert objective.estimated_indices == [0]
    config = objective.get_config()
    assert config["jacobian"] == objective.fit_problem.jacobian_of
    assert config["sbmlsim_core_version"]
    assert objective.check_sensi_orders((), MODE_RES)
    assert not objective.check_sensi_orders((2,), MODE_RES)
    assert objective.check_mode(MODE_RES)

    with pytest.raises(ValueError, match="`jacobian` must be one of"):
        SbmlsimObjective(decay_files(), "problem.yaml", jacobian="exact")
    with pytest.raises(ValueError, match="`x_scales` has 2 entries"):
        SbmlsimObjective(
            decay_files(), "problem.yaml", x_ids=["k"], x_scales=["lin"] * 2
        )
    with pytest.raises(ValueError, match="Unknown parameter scales"):
        SbmlsimObjective(decay_files(), "problem.yaml", x_scales=["ln"])
    with pytest.raises(ValueError, match="missing from `x_ids`"):
        SbmlsimObjective(
            decay_files(), "problem.yaml", x_ids=["other"], x_scales=["lin"]
        )
    with pytest.raises(TypeError, match="Expected a PEtab v1 or v2 problem"):
        petab_files("problem.yaml")


def test_scales_of_the_search_space():
    """The maps between the scales and their derivatives."""
    from pypesto.objective.sbmlsim.sbmlsim import (
        _dscale,
        _dunscale,
        _scale,
        _unscale,
    )

    p, h = 0.3, 1e-6
    for scale in ("lin", "log", "log10"):
        value = _scale(p, scale)
        assert _unscale(value, scale) == pytest.approx(p, rel=1e-14)
        assert _dscale(p, scale) == pytest.approx(
            (_scale(p + h, scale) - _scale(p - h, scale)) / (2 * h), rel=1e-8
        )
        assert _dunscale(value, scale) == pytest.approx(
            (_unscale(value + h, scale) - _unscale(value - h, scale))
            / (2 * h),
            rel=1e-8,
        )


def test_failure_of_every_order():
    """A failed integration is NaN in every derivative and residual."""
    objective = SbmlsimObjective(
        blowup_files(), "problem.yaml", x_scales=["lin"]
    )
    x = np.array([2.0])
    _, _, hess = objective(x, sensi_orders=(0, 1, 2))
    assert np.all(np.isnan(hess))
    res, sres = objective(x, sensi_orders=(0, 1), mode=MODE_RES)
    assert np.all(np.isnan(res))
    assert sres.shape == (objective.fit_problem.n_residuals, 1)
    assert np.all(np.isnan(sres))


def test_importer_of_sbmlsim(boehm):
    """The importer creates sbmlsim-core objectives, and only them."""
    petab_problem = petab.Problem.from_yaml(
        models.get_problem_yaml_path("Boehm_JProteomeRes2014")
    )
    importer = pypesto.petab.PetabImporter(
        petab_problem, simulator_type="sbmlsim"
    )
    with pytest.warns(DeprecationWarning, match="has been moved"):
        objective = importer.create_objective(
            relative_tolerance=RTOL, absolute_tolerance=ATOL
        )
    assert isinstance(objective, SbmlsimObjective)
    problem, x = boehm
    assert objective(problem.get_full_vector(x)) == pytest.approx(
        sbmlsim_objective(problem)(x), rel=1e-12
    )
    with (
        pytest.warns(DeprecationWarning),
        pytest.raises(TypeError, match="AMICI objective creators only"),
    ):
        importer.create_objective(model=object())

    v2_problem = v2.Problem.from_yaml(
        petabtests.get_case_dir("0001", "sbml", "v2.0.0")
        / petabtests.problem_yaml_name("0001")
    )
    with pytest.raises(ValueError, match="'amici' and 'sbmlsim'"):
        pypesto.petab.PetabImporter(v2_problem).create_objective_creator(
            simulator_type="roadrunner"
        )


def test_sbmlsim_optimizer(boehm):
    """The starts of the optimizer of sbmlsim-core run in parallel processes."""
    problem, x = boehm
    problem = copy.deepcopy(problem)
    rng = np.random.default_rng(0)
    starts = rng.uniform(problem.lb, problem.ub, size=(4, problem.dim))
    problem.set_x_guesses([problem.get_full_vector(x0) for x0 in starts])
    optimizer = pypesto.optimize.SbmlsimOptimizer(
        options={"max_iterations": 50}
    )
    assert optimizer.is_least_squares()
    assert "max_iterations" in repr(optimizer)

    together = pypesto.optimize.minimize(
        problem=problem,
        optimizer=optimizer,
        n_starts=4,
        engine=pypesto.engine.MultiProcessEngine(
            n_procs=2, method="forkserver"
        ),
        progress_bar=False,
    )
    alone = pypesto.optimize.minimize(
        problem=problem,
        optimizer=optimizer,
        n_starts=4,
        engine=pypesto.engine.SingleCoreEngine(),
        progress_bar=False,
    )
    objective = sbmlsim_objective(problem)
    for a, b in zip(
        sorted(together.optimize_result.list, key=lambda r: r.id),
        sorted(alone.optimize_result.list, key=lambda r: r.id),
        strict=True,
    ):
        # a run of a start is the same in its own process and in this one
        assert np.array_equal(a.x, b.x)
        assert a.fval == b.fval
        assert a.x.size == problem.dim_full
        assert a.fval == pytest.approx(
            problem.objective(a.x[problem.x_free_indices])
        )
        assert a.fval <= a.fval0
        assert a.fval0 == pytest.approx(
            problem.objective(problem.get_reduced_vector(a.x0)), rel=1e-10
        )
        assert a.exitflag == pypesto.optimize.sbmlsim.exitflag(a.message)
        assert a.exitflag >= 0, a.message
        assert a.n_res > 0 and a.n_sres > 0 and a.n_fval == a.n_grad == 1
        assert a.time > 0 and a.grad.size == problem.dim_full
    # the settings of the optimizer of sbmlsim-core
    settings = optimizer.settings(objective)
    assert settings["max_iterations"] == 50
    assert settings["cost_tolerance"] == max(RTOL, 1e-8)
    assert settings["algorithm"] == "trust_region"
    assert not optimizer._runs


def test_sbmlsim_optimizer_refusals(boehm, monkeypatch):
    """The optimizer refuses objectives and fixed parameters it cannot run."""
    problem, x = boehm
    optimizer = pypesto.optimize.SbmlsimOptimizer()
    fixed = copy.deepcopy(problem)
    fixed.fix_parameters([0], [x[0]])
    with pytest.raises(ValueError, match="fix them in its parameter table"):
        optimizer.minimize(fixed, x0=x[1:], id="0")
    other = pypesto.Problem(
        objective=pypesto.Objective(fun=lambda x: 0.0), lb=[0.0], ub=[1.0]
    )
    with pytest.raises(ValueError, match="SbmlsimObjective, not a Objective"):
        optimizer.minimize(other, x0=np.array([0.5]), id="0")
    with pytest.raises(ValueError, match="Unknown method 'bfgs'"):
        pypesto.optimize.SbmlsimOptimizer("bfgs")
    with pytest.raises(ValueError, match="method of the optimizer"):
        pypesto.optimize.SbmlsimOptimizer(
            options={"algorithm": "trust_region"}
        )
    with pytest.raises(ValueError, match="not read the options .'unknown'."):
        pypesto.optimize.SbmlsimOptimizer(options={"unknown": 1})
    with pytest.raises(ValueError, match="not read the options .'loss'."):
        pypesto.optimize.SbmlsimOptimizer(
            "levenberg_marquardt", options={"loss": "soft_l1"}
        )
    with pytest.raises(ValueError, match="no limit of the evaluations"):
        pypesto.optimize.SbmlsimOptimizer("levenberg_marquardt").set_maxeval(9)
    # an option out of its range is refused by sbmlsim-core
    with pytest.raises(RuntimeError, match="population 2 of the cma_es"):
        pypesto.optimize.SbmlsimOptimizer(
            "cma_es", options={"population": 2}
        ).minimize(problem, x0=x, id="0")
    # a start whose integration fails is a failed start, beside the others
    objective = SbmlsimObjective(
        blowup_files(), "problem.yaml", x_scales=["lin"]
    )
    blowup = pypesto.Problem(objective=objective, lb=[0.01], ub=[10.0])
    blowup.set_x_guesses([[0.1], [2.0]])
    result = pypesto.optimize.minimize(
        problem=blowup,
        optimizer=optimizer,
        n_starts=2,
        progress_bar=False,
    )
    flags = {r.id: r.exitflag for r in result.optimize_result.list}
    assert flags["1"] == -1 and flags["0"] > 0
    failed = next(r for r in result.optimize_result.list if r.id == "1")
    assert "simulation of the optimum failed" in failed.message
    # a run which sbmlsim-core failed
    monkeypatch.setattr(
        optimizer,
        "_run",
        lambda problem, x0, id: {"error": "the run failed", "x": x0},
    )
    result = optimizer.minimize(
        blowup,
        x0=np.array([0.1]),
        id="0",
        optimize_options=pypesto.optimize.OptimizeOptions(),
    )
    assert result.exitflag == -1 and result.message == "the run failed"
    assert not optimizer._runs


def test_fvals_of_many_points(boehm):
    """The function values of many points are the ones of every point."""
    problem, x = boehm
    objective = problem.objective
    rng = np.random.default_rng(1)
    xs = rng.uniform(problem.lb, problem.ub, size=(5, problem.dim))
    fvals = objective.fvals(xs)
    assert fvals.shape == (5,)
    for x_, fval in zip(xs, fvals, strict=True):
        assert fval == pytest.approx(objective(x_), rel=1e-12, abs=1e-9)
    # a failed integration is an infinite function value
    blowup = SbmlsimObjective(blowup_files(), "problem.yaml", x_scales=["lin"])
    assert blowup.fvals(np.array([[0.1], [2.0]]))[1] == np.inf


def decay_problem() -> pypesto.Problem:
    """The pyPESTO problem of :func:`decay_objective`."""
    return pypesto.Problem(objective=decay_objective(), lb=[0.01], ub=[10.0])


def test_parallel_tempering_evaluates_proposals_together():
    """Parallel tempering evaluates the proposals of its chains together."""
    import pypesto.sample as sample

    problem = decay_problem

    def tempering(together: bool, n_chains: int):
        np.random.seed(0)
        sampler = sample.ParallelTemperingSampler(
            internal_sampler=sample.AdaptiveMetropolisSampler(),
            n_chains=n_chains,
            options={"show_progress": False},
        )
        sampler.initialize(problem(), np.array([0.5]))
        assert sampler._evaluates_together()
        if not together:
            sampler._evaluates_together = lambda: False
        sampler.sample(200)
        return sampler.get_samples()

    # one chain: the same random numbers in the same order as one by one,
    # the function values of the batch to their rounding
    alone, together = tempering(False, 1), tempering(True, 1)
    np.testing.assert_allclose(alone.trace_x, together.trace_x, rtol=1e-10)
    np.testing.assert_allclose(
        alone.trace_neglogpost, together.trace_neglogpost, atol=1e-9
    )

    # several chains: each one evaluated at its own proposals
    result = tempering(True, 3)
    assert result.trace_x.shape[0] == 3
    objective = decay_objective()
    for chain_x, chain_fval in zip(
        result.trace_x, result.trace_neglogpost, strict=True
    ):
        for x_, fval in zip(chain_x[::10], chain_fval[::10], strict=True):
            assert fval == pytest.approx(objective(x_), abs=1e-9)


def test_emcee_evaluates_walkers_together():
    """Emcee evaluates its walkers as one batch, the same chains."""
    import pypesto.sample as sample

    pytest.importorskip("emcee")
    problem = decay_problem
    traces = []
    for sampler_args in [{}, {"vectorize": False}]:
        np.random.seed(0)
        emcee_sampler = sample.EmceeSampler(
            nwalkers=4,
            sampler_args=sampler_args,
            run_args={"progress": False},
        )
        emcee_sampler.initialize(problem(), np.array([0.5]))
        assert emcee_sampler.sampler.vectorize == (not sampler_args)
        emcee_sampler.sample(50)
        traces.append(emcee_sampler.get_samples())
    np.testing.assert_allclose(
        traces[0].trace_x, traces[1].trace_x, rtol=1e-10
    )
    np.testing.assert_allclose(
        traces[0].trace_neglogpost, traces[1].trace_neglogpost, atol=1e-9
    )


def test_sbmlsim_optimizer_interface():
    """The optimizers of sbmlsim-core support the common limits."""
    for optimizer in (
        pypesto.optimize.SbmlsimOptimizer(),
        pypesto.optimize.SbmlsimOptimizer("differential_evolution"),
    ):
        assert optimizer.supports_maxiter()
        assert optimizer.supports_maxtime()
        assert optimizer.supports_maxeval()
        optimizer.set_maxiter(7)
        optimizer.set_maxtime(60)
        optimizer.set_maxeval(500)
        assert optimizer.options == {
            "max_iterations": 7,
            "max_seconds": 60.0,
            "max_evaluations": 500,
        }
        assert optimizer.get_default_options() == {"max_iterations": 1000}
    assert pypesto.optimize.SbmlsimOptimizer().check_x0_support(np.ones(1))
    assert not pypesto.optimize.SbmlsimOptimizer(
        "differential_evolution"
    ).check_x0_support(np.ones(1))
    assert "levenberg_marquardt" in repr(
        pypesto.optimize.SbmlsimOptimizer("levenberg_marquardt")
    )
    # the exit flags of the statuses, as scipy's
    exitflag = pypesto.optimize.sbmlsim.exitflag
    assert exitflag("SolverConverged") == exitflag("GradientTolerance") == 1
    assert exitflag("RelativeCostTolerance") == 2
    assert exitflag("RelativeParamTolerance") == 3
    assert exitflag("MaxIter") == exitflag("MaxEvaluations") == 0
    assert exitflag("SolverFailed") == -1


def test_sbmlsim_levenberg_marquardt(boehm):
    """The Levenberg-Marquardt of sbmlsim-core improves on its start."""
    problem, x = boehm
    optimizer = pypesto.optimize.SbmlsimOptimizer(
        "levenberg_marquardt", options={"max_iterations": 20}
    )
    result = optimizer.minimize(problem, x0=x, id="0")
    assert result.fval <= result.fval0
    assert result.n_res > 0


def test_sbmlsim_differential_evolution(boehm):
    """Every start of the evolution searches with its own population."""
    problem, _ = boehm
    problem = copy.deepcopy(problem)
    optimizer = pypesto.optimize.SbmlsimOptimizer(
        "differential_evolution",
        options={"seed": 3, "population": 20, "max_iterations": 5},
    )
    assert "population" in repr(optimizer)
    objective = sbmlsim_objective(problem)
    first, second = (optimizer.settings(objective, k) for k in (0, 1))
    evolution = first["algorithm"]["differential_evolution"]
    assert evolution["population"] == 20 and "population" not in first
    assert (
        evolution["seed"]
        != (second["algorithm"]["differential_evolution"]["seed"])
    )
    assert first == optimizer.settings(objective, 0)
    result = pypesto.optimize.minimize(
        problem=problem,
        optimizer=optimizer,
        n_starts=2,
        engine=pypesto.engine.SingleCoreEngine(),
        progress_bar=False,
    )
    runs = result.optimize_result.list
    assert runs[0].fval != runs[1].fval
    for run in runs:
        assert np.isfinite(run.fval)
        assert run.message.startswith("MaxIter") or "polish" in run.message
        assert run.fval0 is None


def test_sbmlsim_optimizer_settings(boehm):
    """The settings of a method are the ones it reads, its options a block."""
    problem, _ = boehm
    objective = sbmlsim_objective(problem)
    tolerance = max(RTOL, 1e-8)
    lbfgsb = pypesto.optimize.SbmlsimOptimizer(
        "lbfgsb", options={"memory": 20, "max_evaluations": 300}
    )
    assert not lbfgsb.is_least_squares()
    assert lbfgsb.settings(objective) == {
        "max_iterations": 1000,
        "max_evaluations": 300,
        "gradient_tolerance": tolerance,
        "cost_tolerance": tolerance,
        "algorithm": {"lbfgsb": {"memory": 20}},
    }
    # a method without options is its name, without tolerances it reads none
    assert pypesto.optimize.SbmlsimOptimizer("bobyqa").settings(objective) == {
        "max_iterations": 1000,
        "algorithm": "bobyqa",
    }
    # a seeded method draws from another seed per start
    cma_es = pypesto.optimize.SbmlsimOptimizer("cma_es", options={"seed": 5})
    first, second = (
        cma_es.settings(objective, k)["algorithm"]["cma_es"]["seed"]
        for k in (0, 1)
    )
    assert first != second
    assert (
        first == cma_es.settings(objective, 0)["algorithm"]["cma_es"]["seed"]
    )
    for method, entry in sbmlsim_core.FIT_METHODS.items():
        optimizer = pypesto.optimize.SbmlsimOptimizer(method)
        assert optimizer.check_x0_support() == entry["uses_start"]
        assert optimizer.is_least_squares() == (
            entry["kind"] == "least_squares"
        )


@pytest.mark.parametrize("method", sorted(sbmlsim_core.FIT_METHODS))
def test_sbmlsim_optimizer_methods(boehm, method):
    """Every method of sbmlsim-core runs a start of a pyPESTO problem."""
    problem, x = boehm
    options = {"max_iterations": 3}
    if method == "differential_evolution":
        options["polish"] = False
    optimizer = pypesto.optimize.SbmlsimOptimizer(method, options=options)
    result = optimizer.minimize(problem, x0=x, id="0")
    assert np.isfinite(result.fval), result.message
    # every status of the method is a convergence or a limit
    assert result.exitflag == pypesto.optimize.sbmlsim.exitflag(
        result.message.split(" (polish")[0]
    )
    assert result.exitflag >= 0, result.message
    assert result.n_res > 0
    assert (result.n_sres > 0) == (
        sbmlsim_core.FIT_METHODS[method]["kind"]
        in ("least_squares", "gradient")
    )
    if optimizer.fit_method["kind"] in ("least_squares", "gradient"):
        # BOBYQA moves a start next to a bound, as Powell's does; the
        # objective of an evaluation with sensitivities is the one without
        # them to the tolerances, at a start which is the optimum already
        assert result.fval <= result.fval0 * (1 + 1e-9)


@pytest.fixture(scope="module")
def boehm_hierarchical():
    """The hierarchical and the full problem of Boehm with relative data.

    Offsets, scalings and sigmas, as in the tests of the hierarchical
    optimization with AMICI.
    """
    from pypesto.testing.examples import (
        get_Boehm_JProteomeRes2014_hierarchical_petab_corrected_bounds,
    )

    petab_problem = (
        get_Boehm_JProteomeRes2014_hierarchical_petab_corrected_bounds()
    )
    problems = {}
    for hierarchical in (True, False):
        importer = pypesto.petab.PetabImporter(
            petab_problem, simulator_type="sbmlsim", hierarchical=hierarchical
        )
        problems[hierarchical] = importer.create_problem(
            relative_tolerance=RTOL, absolute_tolerance=ATOL
        )
    return petab_problem, problems[True], problems[False]


def test_hierarchical_objective(boehm_hierarchical):
    """The hierarchical objective is the full one at the inner optimum."""
    petab_problem, problem, full = boehm_hierarchical
    assert isinstance(problem, pypesto.problem.HierarchicalProblem)
    objective = sbmlsim_objective(problem)
    assert objective.hierarchical and not sbmlsim_objective(full).hierarchical
    inner_ids = [
        f"{kind}_{observable_id}"
        for kind in ("offset", "scaling")
        for observable_id in ("pSTAT5A_rel", "pSTAT5B_rel", "rSTAT5A_rel")
    ] + ["sd_pSTAT5A_rel", "sd_pSTAT5B_rel", "sd_rSTAT5A_rel"]
    assert sorted(problem.inner_x_names) == sorted(inner_ids)
    assert not set(inner_ids) & set(problem.x_names)
    assert set(problem.x_names) | set(inner_ids) == set(full.x_names)
    assert sorted(problem.relative_observable_ids) == [
        "pSTAT5A_rel",
        "pSTAT5B_rel",
        "rSTAT5A_rel",
    ]
    assert problem.semiquant_observable_ids is None
    assert problem.inner_scales == ["lin"] * len(inner_ids)
    bounds = {
        x_id: (lb, ub)
        for x_id, lb, ub in zip(
            problem.inner_x_names,
            problem.inner_lb,
            problem.inner_ub,
            strict=True,
        )
    }
    assert bounds["sd_pSTAT5A_rel"] == (0.0, np.inf)
    assert bounds["offset_pSTAT5A_rel"] == (-100.0, 100.0)

    x = problem.get_reduced_vector(
        np.asarray(
            [
                petab_problem.x_nominal_scaled[petab_problem.x_ids.index(x_id)]
                for x_id in problem.x_names
            ]
        )
    )
    ret = problem.objective(x, sensi_orders=(0, 1), return_dict=True)
    inner = dict(
        zip(
            problem.inner_x_names, ret[pypesto.C.INNER_PARAMETERS], strict=True
        )
    )
    # the full problem at the inner optimum
    values = dict(
        zip(problem.x_names, problem.get_full_vector(x), strict=True)
    )
    values.update(inner)
    x_full = full.get_reduced_vector(
        np.asarray([values[x_id] for x_id in full.x_names])
    )
    fval, grad = full.objective(x_full, sensi_orders=(0, 1))
    assert ret[pypesto.C.FVAL] == pytest.approx(fval, rel=1e-10)
    outer = [
        full.x_free_indices.index(full.x_names.index(x_id))
        for x_id in np.asarray(problem.x_names)[problem.x_free_indices]
    ]
    # the envelope theorem: the gradient of the outer parameters is the
    # partial one, and the one of the inner parameters vanishes, to the
    # tolerances of the integrator
    scale = np.abs(grad).max()
    assert ret[pypesto.C.GRAD] == pytest.approx(
        grad[outer], rel=1e-6, abs=1e-6 * scale
    )
    inner_free = np.setdiff1d(np.arange(len(grad)), outer)
    assert np.abs(grad[inner_free]).max() < 1e-6 * scale
    # the inner parameters are their closed form: a fit of the full problem
    # in them does not lower the objective
    assert fval <= min(
        full.objective(x_full + step)
        for step in 1e-3 * np.eye(len(x_full))[inner_free]
    )
    # residuals, and many points, of the same profile
    res = problem.objective(x, sensi_orders=(0,), mode=MODE_RES)
    assert 0.5 * res @ res - objective.cost_offset == pytest.approx(fval)
    # the simulation at the inner optimum
    evaluation = objective.simulate(problem.get_full_vector(x))
    assert -evaluation["llh"] == pytest.approx(fval)
    assert objective.fvals(np.array([x, x]))[1] == pytest.approx(fval)


# the conversion of the problem to PEtab v2 says how it converts its scales
@pytest.mark.filterwarnings("ignore:Parameter scales are not supported")
def test_hierarchical_petab_v2(boehm_hierarchical):
    """A hierarchical PEtab v2 problem is the one of PEtab v1."""
    from pypesto.testing.examples import (
        get_Boehm_JProteomeRes2014_hierarchical_petab_v2,
    )

    _, problem, _ = boehm_hierarchical
    importer = pypesto.petab.PetabImporter(
        get_Boehm_JProteomeRes2014_hierarchical_petab_v2(),
        simulator_type="sbmlsim",
        hierarchical=True,
    )
    problem_v2 = importer.create_problem(
        relative_tolerance=RTOL, absolute_tolerance=ATOL
    )
    assert isinstance(problem_v2, pypesto.problem.HierarchicalProblem)
    assert sorted(problem_v2.inner_x_names) == sorted(problem.inner_x_names)
    # the same point, on the scales of each problem
    x_v1 = problem.get_reduced_vector(np.zeros(problem.dim_full))
    values = dict(
        zip(problem.x_names, problem.get_full_vector(x_v1), strict=True)
    )
    x_v2 = problem_v2.get_reduced_vector(
        np.asarray(
            [
                (
                    10 ** values[x_id]
                    if problem.x_scales[problem.x_names.index(x_id)] == "log10"
                    else values[x_id]
                )
                for x_id in problem_v2.x_names
            ]
        )
    )
    ret_v1 = problem.objective(x_v1, return_dict=True)
    ret_v2 = problem_v2.objective(x_v2, return_dict=True)
    assert ret_v2[pypesto.C.FVAL] == pytest.approx(
        ret_v1[pypesto.C.FVAL], rel=1e-8
    )
    inner_v1 = dict(
        zip(
            problem.inner_x_names,
            ret_v1[pypesto.C.INNER_PARAMETERS],
            strict=True,
        )
    )
    inner_v2 = dict(
        zip(
            problem_v2.inner_x_names,
            ret_v2[pypesto.C.INNER_PARAMETERS],
            strict=True,
        )
    )
    assert inner_v2 == pytest.approx(inner_v1, rel=1e-6)


def test_hierarchical_refusals(boehm_hierarchical):
    """Non-quantitative data and mismatched inner parameters are refused."""
    from pypesto.C import MEASUREMENT_TYPE

    petab_problem, problem, _ = boehm_hierarchical
    ordinal = copy.deepcopy(petab_problem)
    ordinal.measurement_df[MEASUREMENT_TYPE] = "ordinal"
    with pytest.raises(NotImplementedError, match="not supported by the 'sbm"):
        SbmlsimObjectiveCreator(ordinal, hierarchical=True)
    with pytest.raises(NotImplementedError, match="not supported by the 'sbm"):
        pypesto.petab.PetabImporter(
            ordinal,
            simulator_type="sbmlsim",
            hierarchical=True,
            validate_petab_hierarchical=False,
        ).create_objective_creator("sbmlsim")
    with pytest.raises(ValueError, match="offsets, scalings and sigmas"):
        SbmlsimInnerCalculator({"a": "ordinal"}, [0.0], [1.0], ["lin"])
    with pytest.raises(ValueError, match="one entry per inner parameter"):
        SbmlsimInnerCalculator({"a": "offset"}, [0.0], [1.0], [])
    # the inner parameters of the calculator are the ones of sbmlsim-core
    objective = sbmlsim_objective(problem)
    files, yaml = petab_files(petab_problem)
    calculator = copy.deepcopy(objective.calculator)
    del calculator.inner_parameter_types["sd_pSTAT5A_rel"]
    with pytest.raises(ValueError, match="not the ones sbmlsim-core solves"):
        SbmlsimObjective(
            files,
            yaml,
            x_ids=objective.x_ids,
            x_scales=objective.x_scales,
            calculator=calculator,
        )
    with pytest.raises(ValueError, match="are no parameters of the objective"):
        SbmlsimObjective(
            files,
            yaml,
            x_ids=[*objective.x_ids, "sd_pSTAT5A_rel"],
            x_scales=[*objective.x_scales, "lin"],
            calculator=objective.calculator,
        )


def test_hierarchical_inner_parameter_scales(boehm_hierarchical):
    """The inner parameters are on their scales, as pyPESTO's solvers give."""
    petab_problem, problem, _ = boehm_hierarchical
    objective = sbmlsim_objective(problem)
    calculator = copy.deepcopy(objective.calculator)
    calculator.scales = [
        "log10" if x_id.startswith("scaling_") else scale
        for x_id, scale in zip(
            calculator.get_inner_par_ids(), calculator.scales, strict=True
        )
    ]
    files, yaml = petab_files(petab_problem)
    scaled = SbmlsimObjective(
        files,
        yaml,
        x_ids=objective.x_ids,
        x_scales=objective.x_scales,
        calculator=calculator,
    )
    x = np.zeros(problem.dim)
    linear = problem.objective(x, return_dict=True)[pypesto.C.INNER_PARAMETERS]
    values = scaled(problem.get_full_vector(x), return_dict=True)[
        pypesto.C.INNER_PARAMETERS
    ]
    expected = [
        np.log10(value) if scale == "log10" else value
        for value, scale in zip(linear, calculator.scales, strict=True)
    ]
    assert values == pytest.approx(expected, rel=1e-12)


# the lower bound 0 of a sigma is -inf on the log10 scale of its plot
@pytest.mark.filterwarnings("ignore:divide by zero encountered in log10")
def test_hierarchical_optimization(boehm_hierarchical):
    """The optimizers of pyPESTO and of sbmlsim-core, with inner parameters."""
    import matplotlib.pyplot as plt

    import pypesto.visualize

    fides = pytest.importorskip("fides")

    petab_problem, problem, _ = boehm_hierarchical
    problem = copy.deepcopy(problem)
    # starts next to the nominal values, away from the plateaus where the
    # simulations of an observable are constant
    x0 = problem.get_reduced_vector(
        np.asarray(
            [
                petab_problem.x_nominal_scaled[petab_problem.x_ids.index(x_id)]
                for x_id in problem.x_names
            ]
        )
    )
    rng = np.random.default_rng(0)
    problem.set_x_guesses(
        [
            problem.get_full_vector(
                np.clip(
                    x0 + rng.normal(0, 0.2, x0.size), problem.lb, problem.ub
                )
            )
            for _ in range(2)
        ]
    )
    for optimizer in (
        pypesto.optimize.SbmlsimOptimizer(options={"max_iterations": 5}),
        pypesto.optimize.ScipyOptimizer(
            method="L-BFGS-B", options={"maxiter": 5}
        ),
        pypesto.optimize.FidesOptimizer(
            hessian_update=fides.BFGS(),
            options={"maxiter": 5},
            verbose=logging.ERROR,
        ),
    ):
        result = pypesto.optimize.minimize(
            problem=problem,
            optimizer=optimizer,
            n_starts=2,
            engine=pypesto.engine.SingleCoreEngine(),
            progress_bar=False,
        )
        for run in result.optimize_result.list:
            fval0 = problem.objective(problem.get_reduced_vector(run.x0))
            assert np.isfinite(run.fval) and run.fval < fval0
            # the inner parameters at the optimum of the start
            ret = problem.objective(
                problem.get_reduced_vector(run.x), return_dict=True
            )
            assert run[pypesto.C.INNER_PARAMETERS] == pytest.approx(
                ret[pypesto.C.INNER_PARAMETERS], rel=1e-12
            )
            # the optimizer evaluates with sensitivities, which take the
            # steps their error test needs
            assert run.fval == pytest.approx(ret[pypesto.C.FVAL], rel=1e-9)
    ax = pypesto.visualize.parameters(result, plot_inner_parameters=True)
    labels = [label.get_text() for label in ax.get_yticklabels()]
    assert "sd_pSTAT5A_rel" in " ".join(labels)
    plt.close("all")
