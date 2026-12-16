"""Test the roadrunner interface."""

import copy
import logging
from types import SimpleNamespace

import benchmark_models_petab as models
import libsbml
import numpy as np
import pandas as pd
import petab.v1 as petab
import petabtests
import pytest
import roadrunner

import pypesto
import pypesto.petab
from pypesto.objective.roadrunner import simulation_to_measurement_df
from pypesto.objective.roadrunner.roadrunner_calculator import (
    get_init_parameter_ids,
    simulate_to_steady_state,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@pytest.mark.parametrize(
    "case, model_type, version",
    [
        (case, "sbml", "v1.0.0")
        for case in petabtests.get_cases(format_="sbml", version="v1.0.0")
    ],
)
def test_petab_case(case, model_type, version):
    """Wrapper for _execute_case for handling test outcomes"""
    try:
        _execute_case_rr(case, model_type, version)
    except Exception as e:
        if isinstance(
            e, NotImplementedError
        ) or "Timepoint-specific parameter overrides" in str(e):
            logger.info(
                f"Case {case} expectedly failed. Required functionality is "
                f"not implemented: {e}"
            )
            pytest.skip(str(e))
        else:
            raise e


def _execute_case_rr(case, model_type, version):
    """Run a single PEtab test suite case"""
    case = petabtests.test_id_str(case)
    logger.info(f"Case {case}")

    # case folder
    case_dir = petabtests.get_case_dir(case, model_type, version)

    # load solution
    solution = petabtests.load_solution(
        case, format=model_type, version=version
    )
    gt_llh = solution[petabtests.LLH]
    gt_simulation_dfs = solution[petabtests.SIMULATION_DFS]
    tol_llh = solution[petabtests.TOL_LLH]
    tol_simulations = solution[petabtests.TOL_SIMULATIONS]

    # import petab problem
    yaml_file = case_dir / petabtests.problem_yaml_name(case)

    importer = pypesto.petab.PetabImporter.from_yaml(
        yaml_file, simulator_type="roadrunner"
    )
    petab_problem = importer.petab_problem
    obj = importer.create_problem().objective

    # the scaled parameters
    problem_parameters = importer.petab_problem.x_nominal_free_scaled

    # simulate
    ret = obj(problem_parameters, sensi_orders=(0,), return_dict=True)

    # extract results
    llh = -ret["fval"]
    simulation_df = simulation_to_measurement_df(
        ret["simulation_results"], petab_problem.measurement_df
    )

    simulation_df = simulation_df.rename(
        columns={petab.SIMULATION: petab.MEASUREMENT}
    )
    petab.check_measurement_df(simulation_df, petab_problem.observable_df)
    simulation_df = simulation_df.rename(
        columns={petab.MEASUREMENT: petab.SIMULATION}
    )
    simulation_df[petab.TIME] = simulation_df[petab.TIME].astype(int)

    # check if matches
    llhs_match = petabtests.evaluate_llh(llh, gt_llh, tol_llh)
    simulations_match = petabtests.evaluate_simulations(
        [simulation_df], gt_simulation_dfs, tol_simulations
    )

    # log matches
    logger.log(
        logging.INFO if simulations_match else logging.ERROR,
        f"LLH: simulated: {llh}, expected: {gt_llh}, match = {llhs_match}",
    )
    logger.log(
        logging.INFO if simulations_match else logging.ERROR,
        f"Simulations: match = {simulations_match}",
    )

    if not all([llhs_match, simulations_match]):
        logger.error(f"Case {version}/{model_type}/{case} failed.")
        raise AssertionError(
            f"Case {case}: Test results do not match expectations"
        )

    logger.info(f"Case {version}/{model_type}/{case} passed.")


def test_deepcopy():
    """Test that deepcopy works as intended"""
    model_name = "Boehm_JProteomeRes2014"
    petab_problem = petab.Problem.from_yaml(
        models.get_problem_yaml_path(model_name)
    )
    petab_problem.model_name = model_name
    importer = pypesto.petab.PetabImporter(
        petab_problem, simulator_type="roadrunner"
    )
    problem_parameters = petab_problem.x_nominal_free_scaled

    problem = importer.create_problem()
    obj = problem.objective

    problem_copied = copy.deepcopy(problem)
    copied_objective = problem_copied.objective

    assert obj(problem_parameters) == copied_objective(problem_parameters)

    # !!not adviced, only done here for testing purposes!!
    obj.roadrunner_instance.removeParameter(
        "pSTAT5A_rel", forceRegenerate=False
    )
    obj.roadrunner_instance.addParameter("pSTAT5A_rel", 0.0, False)
    obj.roadrunner_instance.addAssignmentRule(
        "pSTAT5A_rel", "(100 * pApB + 200 * pApA * specC17)"
    )

    assert obj(problem_parameters) != copied_objective(problem_parameters)


def test_multiprocessing():
    """Test that multiprocessing works as intended"""
    model_name = "Boehm_JProteomeRes2014"
    petab_problem = petab.Problem.from_yaml(
        models.get_problem_yaml_path(model_name)
    )
    petab_problem.model_name = model_name
    importer = pypesto.petab.PetabImporter(
        petab_problem, simulator_type="roadrunner"
    )

    problem = importer.create_problem()
    # start 30 times from the same point
    start_points = [problem.get_full_vector(problem.get_startpoints(1))] * 30
    problem.set_x_guesses(np.vstack(start_points))

    # for later comparisons, do one optimization run with single core
    result_single = pypesto.optimize.minimize(
        problem=problem,
        n_starts=1,
        engine=pypesto.engine.SingleCoreEngine(),
        progress_bar=False,
    )

    engine = pypesto.engine.MultiProcessEngine(n_procs=8)

    result = pypesto.optimize.minimize(
        problem=problem,
        n_starts=15,
        engine=engine,
        progress_bar=True,
    )
    assert np.all(
        [
            fval == result_single.optimize_result.fval[0]
            for fval in result.optimize_result.fval
        ]
    )


def test_initial_values_do_not_leak_between_conditions():
    """Initial values set for one condition must not change later ones."""
    case_dir = petabtests.get_case_dir("0018", "sbml", "v1.0.0")
    petab_problem = petab.Problem.from_yaml(
        case_dir / petabtests.problem_yaml_name("0018")
    )
    # preeq_c0 sets A = 0 and B = 2. preeq_c1 leaves both at their model
    # values: A from its initial assignment A = a0 = 3, B = b0 = 1. So its
    # steady state is B = k1 / (k1 + k2) * (A + B) = 0.3 / 0.9 * 4
    condition_df = petab_problem.condition_df
    condition_df.loc["preeq_c1"] = condition_df.loc["preeq_c0"]
    condition_df.loc["preeq_c1", ["A", "B"]] = np.nan
    petab_problem.parameter_df.loc["a0"] = {
        petab.PARAMETER_SCALE: petab.LIN,
        petab.LOWER_BOUND: 0,
        petab.UPPER_BOUND: 10,
        petab.NOMINAL_VALUE: 3,
        petab.ESTIMATE: 0,
    }
    condition_df.loc["c1"] = condition_df.loc["c0"]
    petab_problem.measurement_df = pd.concat(
        [
            petab_problem.measurement_df,
            pd.DataFrame(
                {
                    petab.OBSERVABLE_ID: ["obs_b", "obs_b"],
                    petab.PREEQUILIBRATION_CONDITION_ID: ["preeq_c1"] * 2,
                    petab.SIMULATION_CONDITION_ID: ["c1"] * 2,
                    petab.TIME: [0, 10],
                    petab.MEASUREMENT: [0.1, 0.1],
                }
            ),
        ],
        ignore_index=True,
    )
    objective = (
        pypesto.petab.PetabImporter(petab_problem, simulator_type="roadrunner")
        .create_problem()
        .objective
    )
    ret = objective(
        petab_problem.x_nominal_free_scaled,
        sensi_orders=(0,),
        return_dict=True,
    )
    simulation_df = simulation_to_measurement_df(
        ret["simulation_results"], petab_problem.measurement_df
    )
    c1_t0 = simulation_df[
        (simulation_df[petab.SIMULATION_CONDITION_ID] == "c1")
        & (simulation_df[petab.TIME] == 0)
    ]
    assert c1_t0[petab.SIMULATION].tolist() == pytest.approx([4 / 3])


@pytest.mark.parametrize(
    "rules, initial_assignments, expected",
    [
        # q = 2 * b with the assignment rule b := k
        ({"b": "k"}, {"q": "2 * b"}, {"k"}),
        # a = 2 * b with b = c, both initial assignments
        ({}, {"a": "2 * b", "b": "c"}, {"c"}),
    ],
)
def test_init_parameter_ids(rules, initial_assignments, expected):
    """Only parameters that no formula computes are set via init().

    Setting init() of a computed parameter would replace its formula.
    """
    document = libsbml.SBMLDocument(3, 2)
    model = document.createModel()
    for par_id in {"k", "c"} | set(rules) | set(initial_assignments):
        parameter = model.createParameter()
        parameter.setId(par_id)
        parameter.setValue(1.0)
        parameter.setConstant(par_id not in rules)
    for variable, formula in rules.items():
        rule = model.createAssignmentRule()
        rule.setVariable(variable)
        rule.setMath(libsbml.parseL3Formula(formula))
    for symbol, formula in initial_assignments.items():
        initial_assignment = model.createInitialAssignment()
        initial_assignment.setSymbol(symbol)
        initial_assignment.setMath(libsbml.parseL3Formula(formula))
    rr = roadrunner.RoadRunner(libsbml.writeSBMLToString(document))
    petab_problem = SimpleNamespace(model=SimpleNamespace(sbml_model=model))

    assert get_init_parameter_ids(rr, petab_problem) == expected


def test_steady_state_of_slow_decay():
    """A state with a 19 h half-life (in seconds) still reaches 0."""
    rr = roadrunner.RoadRunner()
    rr.addParameter("k", 1e-5, False)
    rr.addParameter("x", 1.0, False)
    rr.addRateRule("x", "-k * x")

    assert simulate_to_steady_state(rr)[1] == pytest.approx([0], abs=1e-12)


@pytest.mark.parametrize("scale", ["log", "log10"])
def test_log_laplace_llh(scale):
    """Log-Laplace LLH normalises with the measurement, not the simulation."""
    from scipy.stats import laplace

    from pypesto.objective.roadrunner.roadrunner_calculator import LLH_TYPES

    measurement, simulation, sigma = 2.0, 3.0, 0.5
    log_fn = {"log": np.log, "log10": np.log10}[scale]
    # density of m with log_fn(m) ~ Laplace(log_fn(y), sigma), change of variables
    expected = laplace.logpdf(
        log_fn(measurement), loc=log_fn(simulation), scale=sigma
    ) - np.log(measurement * {"log": 1, "log10": np.log(10)}[scale])
    llh = LLH_TYPES[f"{scale}_laplace"](measurement, simulation, sigma)
    assert np.isclose(llh, expected)
