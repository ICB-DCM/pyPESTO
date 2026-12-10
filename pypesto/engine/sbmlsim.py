"""Engine sharing the CPUs between processes and the threads of sbmlsim-core."""

from __future__ import annotations

import copy
import logging
import os
from typing import TYPE_CHECKING, Any

from ..util import tqdm
from .base import Engine
from .multi_process import MultiProcessEngine
from .task import Task

if TYPE_CHECKING:
    from ..objective.sbmlsim import SbmlsimObjective

logger = logging.getLogger(__name__)


class SbmlsimEngine(Engine):
    """Parallelize tasks over processes and simulations over Rust threads.

    The engine for problems with a
    :class:`pypesto.objective.sbmlsim.SbmlsimObjective`. Every evaluation of
    the objective runs its simulations on the thread pool of sbmlsim-core in
    Rust, in parallel and with the GIL released; what remains in Python is
    the work of the optimizer, which runs one task (e.g. one start of a
    multi-start optimization or one parameter of a profile) at a time per
    process. The engine splits the CPUs between processes, which run the
    tasks in parallel, and the threads of sbmlsim-core in each of them,
    which run the simulations of an evaluation in parallel:

    * The tasks are independent, so they get the CPUs first: one process
      per task, up to one per CPU. A multi-start optimization with at least
      as many starts as CPUs runs one process per CPU with one thread each.
    * The CPUs the tasks leave are threads of sbmlsim-core, ``n_cpus //
      n_procs`` per process, as many as an evaluation of the gradient has
      simulations: one per experiment with forward sensitivities,
      ``2 k + 1`` per experiment of ``k`` parameters with central
      differences (``k + 1`` with forward differences). A
      profile of three parameters on 24 CPUs runs three processes with up
      to eight threads each.
    * A single task runs in the calling process, without pickling, on the
      threads the objective was created with.

    The CPUs are never oversubscribed by one pool of all CPUs per process.
    Each process compiles the problem once per task, which sbmlsim-core
    loads from its disk cache in milliseconds.

    The starts of a multi-start optimization with the
    :class:`pypesto.optimize.SbmlsimOptimizer` need no processes: their
    optimizer runs in Rust, so the engine runs all of them in one call of
    sbmlsim-core, next to each other on one thread pool of ``threads``
    threads (all CPUs by default), which the starts share with the
    simulations of their evaluations. A start whose evaluation runs fewer
    simulations than there are threads leaves the others to the starts
    beside it.

    Parameters
    ----------
    n_procs:
        The largest number of processes. Defaults to the number of CPUs.
    threads:
        The threads of sbmlsim-core in each of several processes. Defaults
        to the CPUs divided by the number of processes.
    method:
        The start method of the processes, see
        :class:`pypesto.engine.MultiProcessEngine`.
    """

    def __init__(
        self,
        n_procs: int | None = None,
        threads: int | None = None,
        method: str | None = None,
    ):
        super().__init__()
        self.n_procs: int | None = n_procs
        self.threads: int | None = threads
        self.method: str | None = method

    def execute(
        self, tasks: list[Task], progress_bar: bool | None = None
    ) -> list[Any]:
        """Execute the tasks on processes and threads.

        Parameters
        ----------
        tasks:
            List of tasks to execute.
        progress_bar:
            Whether to display a progress bar.

        Returns
        -------
        A list of results in the order of the tasks.
        """
        if not tasks:
            return []
        if _rust_starts(tasks):
            return self._execute_starts(tasks, progress_bar)
        objectives = _sbmlsim_objectives(tasks[0])
        if not objectives:
            raise ValueError(
                "The SbmlsimEngine requires tasks with an SbmlsimObjective; "
                "use the MultiProcessEngine for other objectives."
            )
        n_procs, threads = self.split(objectives[0], len(tasks))
        logger.debug(
            f"Running {len(tasks)} tasks on {n_procs} processes with "
            f"{threads} threads of sbmlsim-core each."
        )

        if n_procs == 1:
            # one process: the tasks share the compiled problem of the
            # objective, on the threads of its own pool
            return [
                task.execute()
                for task in tqdm(tasks, total=len(tasks), enable=progress_bar)
            ]

        # the copies share the compiled problem until they are pickled; the
        # processes compile it again with the threads of the split
        copied_tasks = [copy.deepcopy(task) for task in tasks]
        for task in copied_tasks:
            for objective in _sbmlsim_objectives(task):
                objective.threads = threads
        engine = MultiProcessEngine(n_procs=n_procs, method=self.method)
        return engine.execute(copied_tasks, progress_bar=progress_bar)

    def _execute_starts(
        self, tasks: list[Task], progress_bar: bool | None
    ) -> list[Any]:
        """Run the starts of the SbmlsimOptimizer in one call of sbmlsim-core.

        Parameters
        ----------
        tasks:
            The optimizer tasks, of one optimizer and one problem.
        progress_bar:
            Whether to display a progress bar of the results.

        Returns
        -------
        The optimizer results in the order of the tasks.
        """
        from ..optimize.sbmlsim import sbmlsim_objective

        optimizer = tasks[0].optimizer
        problem = tasks[0].problem
        objective = sbmlsim_objective(problem)
        threads = self.threads or os.cpu_count() or 1
        fit_problem = objective.fit_problem
        if fit_problem.threads != threads:
            # a pool of all threads, which the starts share
            fit_problem = objective.sbmlsim_problem.fit_problem(
                threads=threads, jacobian=fit_problem.jacobian_of
            )
        logger.debug(
            f"Running {len(tasks)} starts in sbmlsim-core on {threads} "
            "threads."
        )
        runs = optimizer.run(
            problem, [task.x0 for task in tasks], fit_problem=fit_problem
        )
        for task, run in zip(tasks, runs, strict=True):
            optimizer._runs[task.id] = run
        try:
            return [
                task.execute()
                for task in tqdm(tasks, total=len(tasks), enable=progress_bar)
            ]
        finally:
            optimizer._runs.clear()

    def split(
        self, objective: SbmlsimObjective, n_tasks: int
    ) -> tuple[int, int]:
        """Get the processes and the threads per process for the tasks.

        Parameters
        ----------
        objective:
            The objective of the tasks.
        n_tasks:
            The number of tasks.

        Returns
        -------
        The number of processes and the threads of sbmlsim-core in each.
        """
        n_cpus = os.cpu_count() or 1
        n_procs = max(1, min(self.n_procs or n_cpus, n_tasks))
        threads = self.threads or max(
            1, min(n_cpus // n_procs, objective.simulations_per_gradient)
        )
        return n_procs, threads


def _rust_starts(tasks: list[Task]) -> bool:
    """Check whether tasks are starts of one SbmlsimOptimizer and problem."""
    from ..optimize.sbmlsim import SbmlsimOptimizer
    from ..optimize.task import OptimizerTask

    first = tasks[0]
    return all(
        isinstance(task, OptimizerTask)
        and isinstance(task.optimizer, SbmlsimOptimizer)
        and task.optimizer is first.optimizer
        and task.problem is first.problem
        for task in tasks
    )


def _sbmlsim_objectives(task: Task) -> list[SbmlsimObjective]:
    """Get the sbmlsim-core objectives of the problem of a task."""
    from ..objective.sbmlsim import SbmlsimObjective

    problem = getattr(task, "problem", None)
    stack = [getattr(problem, "objective", None)]
    found = []
    while stack:
        objective = stack.pop()
        if isinstance(objective, SbmlsimObjective):
            found.append(objective)
        stack.extend(getattr(objective, "_objectives", []))
    return found
