"""
sbmlsim-core objective
======================

Objective functions of PEtab problems simulated by
`sbmlsim-core <https://github.com/matthiaskoenig/sbmlsim-core>`_, which
compiles the SBML models and the PEtab tables to native code and integrates
them with CVODE in Rust. All simulations of one evaluation run in one batch on
a thread pool of the engine, with the GIL released.
"""

# the objective is documented in `pypesto.objective`, which exports it
__all__ = [
    "SbmlsimInnerCalculator",
    "petab_files",
]

from .sbmlsim import SbmlsimInnerCalculator, SbmlsimObjective, petab_files
