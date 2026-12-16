"""RoadRunner calculator for PEtab problems.

Handles all RoadRunner.simulate calls, calculates likelihoods and residuals.
"""

from __future__ import annotations

import numbers
from collections.abc import Sequence

import numpy as np

from ...C import (
    FVAL,
    MODE_FUN,
    MODE_RES,
    RES,
    ROADRUNNER_LLH,
    ROADRUNNER_SIMULATION,
    TIME,
    ModeType,
)
from .utils import (
    ExpData,
    SolverOptions,
    simulation_to_measurement_df,
    unscale_parameters,
)

try:
    import petab.v1 as petab
    from petab.v1.parameter_mapping import ParMappingDictQuadruple
except ImportError:
    petab = None
try:
    import roadrunner
except ImportError:
    roadrunner = None

LLH_TYPES = {
    "lin_normal": lambda measurement, simulation, sigma: (
        -0.5
        * (
            np.log(2 * np.pi * (sigma**2))
            + ((measurement - simulation) / sigma) ** 2
        )
    ),
    "log_normal": lambda measurement, simulation, sigma: (
        -0.5
        * (
            np.log(2 * np.pi * (sigma**2) * (measurement**2))
            + ((np.log(measurement) - np.log(simulation)) / sigma) ** 2
        )
    ),
    "log10_normal": lambda measurement, simulation, sigma: (
        -0.5
        * (
            np.log(2 * np.pi * (sigma**2) * (measurement**2) * np.log(10) ** 2)
            + ((np.log10(measurement) - np.log10(simulation)) / sigma) ** 2
        )
    ),
    "lin_laplace": lambda measurement, simulation, sigma: (
        -np.log(2 * sigma) - (np.abs(measurement - simulation) / sigma)
    ),
    "log_laplace": lambda measurement, simulation, sigma: (
        -np.log(2 * sigma * measurement)
        - (np.abs(np.log(measurement) - np.log(simulation)) / sigma)
    ),
    "log10_laplace": lambda measurement, simulation, sigma: (
        -np.log(2 * sigma * measurement * np.log(10))
        - (np.abs(np.log10(measurement) - np.log10(simulation)) / sigma)
    ),
}


class RoadRunnerCalculator:
    """Class to handle RoadRunner simulation and obtain objective value."""

    def __init__(self):
        # model initial values of the parameters set via init(), see
        # get_init_parameter_ids; filled on the first call
        # shortcut: computed once, so later changes to the model's initial
        #  assignments are not picked up; recompute if that is ever needed
        self._init_defaults: dict[str, float] | None = None

    def __call__(
        self,
        x_dct: dict,  # TODO: sensi_order support
        mode: ModeType,
        roadrunner_instance: roadrunner.RoadRunner,
        edatas: list[ExpData],
        x_ids: Sequence[str],
        parameter_mapping: list[ParMappingDictQuadruple],
        petab_problem: petab.Problem,
        solver_options: SolverOptions | None = None,
    ):
        """Perform the RoadRunner call and obtain objective function values.

        Parameters
        ----------
        x_dct:
            Parameter dictionary.
        mode:
            Mode of the call.
        roadrunner_instance:
            RoadRunner instance.
        edatas:
            List of ExpData.
        x_ids:
            Sequence of parameter IDs.
        parameter_mapping:
            Parameter parameter_mapping.
        petab_problem:
            PEtab problem.
        solver_options:
            Solver options of the roadrunner instance Integrator. These will
            modify the roadrunner instance inplace.

        Returns
        -------
        Tuple of objective function values.
        """
        # sanity check that edatas and conditions are consistent
        if len(edatas) != len(parameter_mapping):
            raise ValueError(
                "Number of edatas and conditions are not consistent."
            )
        if solver_options is None:
            solver_options = SolverOptions()
        # apply solver options
        solver_options.apply_to_roadrunner(roadrunner_instance)
        if self._init_defaults is None:
            self._init_defaults = {
                par_id: roadrunner_instance[f"init({par_id})"]
                for par_id in get_init_parameter_ids(
                    roadrunner_instance, petab_problem
                )
            }
        simulation_results = {}
        llh_tot = 0
        for edata, mapping_per_condition in zip(
            edatas, parameter_mapping, strict=True
        ):
            sim_res, llh = self.simulate_per_condition(
                x_dct, roadrunner_instance, edata, mapping_per_condition
            )
            simulation_results[edata.condition_id] = sim_res
            llh_tot += llh

        if mode == MODE_FUN:
            return {
                FVAL: -llh_tot,
                ROADRUNNER_SIMULATION: simulation_results,
                ROADRUNNER_LLH: llh_tot,
            }
        if mode == MODE_RES:  # TODO: speed up by not using pandas
            simulation_df = simulation_to_measurement_df(
                simulation_results, petab_problem.measurement_df
            )
            res_df = petab.calculate_residuals(
                petab_problem.measurement_df,
                simulation_df,
                petab_problem.observable_df,
                petab_problem.parameter_df,
            )
            return {
                RES: res_df,
                ROADRUNNER_SIMULATION: simulation_results,
                FVAL: -llh_tot,
            }

    def simulate_per_condition(
        self,
        x_dct: dict,
        roadrunner_instance: roadrunner.RoadRunner,
        edata: ExpData,
        parameter_mapping_per_condition: ParMappingDictQuadruple,
    ) -> tuple[np.ndarray, float]:
        """Simulate the model for a single condition.

        Parameters
        ----------
        x_dct:
            Parameter dictionary.
        roadrunner_instance:
            RoadRunner instance.
        edata:
            ExpData of a single condition.
        parameter_mapping_per_condition:
            Parameter parameter_mapping for a single condition.

        Returns
        -------
        Tuple of simulation results in form of a numpy array and the
        negative log-likelihood.
        """
        # get timepoints and outputs to simulate
        timepoints = list(edata.timepoints)
        if timepoints[0] != 0.0:
            timepoints = [0.0] + timepoints
        if len(timepoints) == 1:
            timepoints = [0.0] + timepoints
        observables_ids = edata.get_observable_ids()
        # if the first and third parameter mappings are not empty, we need
        # to pre-equlibrate the model
        if (
            parameter_mapping_per_condition[0]
            and parameter_mapping_per_condition[2]
        ):
            _, params, states = self.get_condition_values(
                x_dct,
                roadrunner_instance,
                parameter_mapping_per_condition,
                preeq=True,
            )
            self._start_first_period(roadrunner_instance, params, states)
            state_ids, state_ss = simulate_to_steady_state(roadrunner_instance)
            roadrunner_instance.reset()
            par_map, params, states = self.get_condition_values(
                x_dct, roadrunner_instance, parameter_mapping_per_condition
            )
            # no reset(): initial assignments keep their pre-equilibration
            # values, states continue from the steady state
            roadrunner_instance.setValues(params)
            roadrunner_instance.setValues(state_ids, state_ss)
            roadrunner_instance.setValues(states)
        else:
            par_map, params, states = self.get_condition_values(
                x_dct, roadrunner_instance, parameter_mapping_per_condition
            )
            self._start_first_period(roadrunner_instance, params, states)

        sim_res = roadrunner_instance.simulate(
            times=timepoints, selections=[TIME] + observables_ids
        )

        llhs = calculate_llh(sim_res, edata, par_map, roadrunner_instance)

        # reset the model
        roadrunner_instance.reset()

        return sim_res, llhs

    def get_condition_values(
        self,
        problem_parameters: dict,
        roadrunner_instance: roadrunner.RoadRunner | None = None,
        parameter_mapping: ParMappingDictQuadruple | None = None,
        preeq: bool = False,
    ) -> tuple[dict, dict, dict]:
        """Get the values of a condition, to be set on the roadrunner instance.

        Parameters
        ----------
        roadrunner_instance:
            RoadRunner instance to fill in parameters
        problem_parameters:
            Problem parameters as parameterId=>value dict. Only
            parameters included here will be set. Remaining parameters will
            be used as already set in `amici_model` and `edata`.
        parameter_mapping:
            Parameter mapping for current condition. Quadruple of dicts,
            where the first dict contains the parameter mapping for pre-
            equilibration, the second dict contains the parameter mapping
            for the simulation, the third and fourth dict contain the scaling
            factors for the pre-equilibration and simulation, respectively.
        preeq:
            Whether to get the values for pre-equilibration.

        Returns
        -------
        Tuple of
        * all values, as mapping of model entity IDs to values,
        * the values of parameters,
        * the values of states (species and rate rule targets) to set. A NaN
          in the condition table means the state keeps its value from
          pre-equilibration, so it is left out.
        """
        mapping = parameter_mapping[1]  # default: simulation condition mapping
        scaling = parameter_mapping[3]  # default: simulation condition scaling
        if preeq:
            mapping = parameter_mapping[0]  # pre-equilibration mapping
            scaling = parameter_mapping[2]  # pre-equilibration scaling

        # Parameter parameter_mapping may contain parameter_ids as values,
        # these *must* be replaced

        def _get_par(model_par, val):
            """Get parameter value from problem_parameters and mapping.

            Replace parameter IDs in parameter_mapping dicts by values from
            problem_parameters where necessary
            """
            if isinstance(val, str):
                try:
                    # estimated parameter
                    return problem_parameters[val]
                except KeyError:
                    # condition table overrides must have been handled already,
                    # e.g. by the PEtab parameter parameter_mapping, but
                    # parameters from InitialAssignments may still be present.
                    if mapping[val] == model_par:
                        # prevent infinite recursion
                        raise
                    return _get_par(val, mapping[val])
            if model_par in problem_parameters:
                # user-provided
                return problem_parameters[model_par]
            # prevent nan-propagation in derivative
            if np.isnan(val):
                return 0.0
            # constant value
            return val

        mapping_values = {
            key: _get_par(key, val) for key, val in mapping.items()
        }
        # we assume the parameters to be given in the scale defined in the
        # petab problem. Thus, they need to be unscaled.
        mapping_values = unscale_parameters(mapping_values, scaling)
        state_ids = set(
            roadrunner_instance.model.getFloatingSpeciesIds()
        ) | set(roadrunner_instance.getRateRuleIds())
        params = {}
        states = {}
        for key, value in mapping_values.items():
            if key not in state_ids:
                params[key] = value
            elif isinstance(mapping[key], str) or not np.isnan(mapping[key]):
                states[key] = float(value)
        return mapping_values, params, states

    def _start_first_period(
        self,
        roadrunner_instance: roadrunner.RoadRunner,
        params: dict,
        states: dict,
    ) -> None:
        """Set the values of the first period and initialize the model.

        Initial assignments are evaluated once, here, with these values.
        ``reset()`` evaluates them from initial values (``init()``), so the
        parameters they depend on are set as initial values. Setting
        ``init()`` is slow, so only changed values are written.
        """
        values = params | states
        init_values = {
            f"init({par_id})": values.get(par_id, default)
            # empty if simulate_per_condition is called without __call__
            for par_id, default in (self._init_defaults or {}).items()
        }
        # resetAll() restores all other parameters to their initial
        # values, so init() values go first
        changed = {
            key: value
            for key, value in init_values.items()
            if roadrunner_instance[key] != value
        }
        for key, value in changed.items():
            roadrunner_instance.model[key] = value
        if changed:
            roadrunner_instance.resetAll()
        roadrunner_instance.setValues(params)
        roadrunner_instance.reset()
        roadrunner_instance.setValues(states)


def simulate_to_steady_state(
    roadrunner_instance: roadrunner.RoadRunner,
) -> tuple[list[str], list[float]]:
    """Simulate from the current state until it no longer changes.

    RoadRunner's steady state solver starts from the initial values instead,
    which loses the values set for pre-equilibration.

    Returns
    -------
    The IDs of the states and their steady state values.
    """
    # only cvode has tolerances, the others get cvode's defaults
    integrator = roadrunner_instance.integrator
    atol = getattr(integrator, "absolute_tolerance", 1e-12)
    rtol = getattr(integrator, "relative_tolerance", 1e-6)
    t_start = 0.0
    # long horizons are cheap: cvode takes large steps near a steady state
    for t_end in (10.0**exponent for exponent in range(3, 11)):
        roadrunner_instance.simulate(t_start, t_end, 2)
        t_start = t_end
        rates = roadrunner_instance.getRatesOfChangeNamedArray()
        state_ids = [name.rstrip("'") for name in rates.colnames]
        state_values = [roadrunner_instance[name] for name in state_ids]
        if np.all(np.abs(rates[0]) <= atol + rtol * np.abs(state_values)):
            return state_ids, state_values
    raise RuntimeError(
        f"Pre-equilibration did not reach a steady state until t={t_end}."
    )


def get_init_parameter_ids(
    roadrunner_instance: roadrunner.RoadRunner, petab_problem: petab.Problem
) -> set[str]:
    """Get the parameters that must be set as initial values (``init()``).

    These are rate rule targets, which ``reset()`` restores to their initial
    value, and parameters used in initial assignments to parameters, which
    ``reset()`` evaluates from initial values only. Parameters that are
    computed by an initial assignment or an assignment rule are left out:
    setting their initial value would replace that formula.
    """

    def _names(node):
        if node.isName():
            yield node.getName()
        for i in range(node.getNumChildren()):
            yield from _names(node.getChild(i))

    global_parameter_ids = set(
        roadrunner_instance.model.getGlobalParameterIds()
    )
    # initial assignments removed from the roadrunner model do not count
    parameter_ia_targets = global_parameter_ids & set(
        roadrunner_instance.getInitialAssignmentIds()
    )
    sbml_model = petab_problem.model.sbml_model
    # follow assignment rules, which are also evaluated from initial values
    to_visit = [
        name
        for ia in sbml_model.getListOfInitialAssignments()
        if ia.getSymbol() in parameter_ia_targets
        for name in _names(ia.getMath())
    ]
    ids = set(roadrunner_instance.getRateRuleIds())
    while to_visit:
        name = to_visit.pop()
        if name in ids:
            continue
        ids.add(name)
        rule = sbml_model.getAssignmentRuleByVariable(name)
        if rule is not None:
            to_visit.extend(_names(rule.getMath()))
    return {
        par_id
        for par_id in ids & global_parameter_ids
        if par_id not in parameter_ia_targets
        and sbml_model.getAssignmentRuleByVariable(par_id) is None
    }


def calculate_llh(
    simulations: np.ndarray,
    edata: ExpData,
    parameter_mapping: dict,
    roadrunner_instance: roadrunner.RoadRunner,
) -> float:
    """Calculate the negative log-likelihood for a single condition.

    Parameters
    ----------
    simulations:
        Simulations of condition.
    edata:
        ExpData of a single condition.
    parameter_mapping:
        Parameter mapping for the condition.
    roadrunner_instance:
        RoadRunner instance. Needed to retrieve complex formulae.

    Returns
    -------
    float:
        Negative log-likelihood.
    """
    # if 0 is not in timepoints, remove the first row of the simulation
    if 0.0 not in edata.timepoints:
        simulations = simulations[1:, :]

    if not np.array_equal(simulations[:, 0], edata.timepoints):
        raise ValueError(
            "Simulation and Measurement have different timepoints."
        )
    # check that simulation and condition have same dimensions and timepoints
    if simulations.shape != edata.measurements.shape:
        raise ValueError(
            "Simulation and Measurement have different dimensions."
        )
    # we can now drop the timepoints
    simulations = simulations[:, 1:]
    measurements = edata.measurements[:, 1:]

    def _fill_in_noise_formula(noise_formula):
        """Fill in the noise formula."""
        if isinstance(noise_formula, numbers.Number):
            return float(noise_formula)
        # if it is not a number, it is assumed to be a string
        if noise_formula in parameter_mapping.keys():
            return parameter_mapping[noise_formula]
        # if the string starts with "noiseFormula_" it is saved in the model
        if noise_formula.startswith("noiseFormula_"):
            return roadrunner_instance.getValue(noise_formula)

    # replace noise formula with actual value from mapping
    noise_formulae = np.array(
        [_fill_in_noise_formula(formula) for formula in edata.noise_formulae]
    )
    # check that the rows of noise are the columns of the simulation
    if noise_formulae.shape[0] != simulations.shape[1]:
        raise ValueError("Noise and Simulation have different dimensions.")
    # per observable, decide on the llh function based on the noise dist
    llhs = np.array(
        [
            LLH_TYPES[noise_dist](
                measurements[:, i], simulations[:, i], noise_formulae[i]
            )
            for i, noise_dist in enumerate(edata.noise_distributions)
        ]
    ).transpose()
    # check whether all nan values in llhs coincide with nan measurements
    if not np.all(np.isnan(llhs) == np.isnan(measurements)):
        return np.nan

    # sum over all observables, ignoring nans
    llhs = np.nansum(llhs)

    return llhs
