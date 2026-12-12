Contribute
==========

Workflow
--------

If you start working on a new feature or a fix, please create an issue on
GitHub briefly describing the issue and assign yourself.
Your startpoint should always be the ``main`` branch, which contains the
latest updates.

Create an own branch or fork, on which you can implement your changes. To
get your work merged, please:

1. create a pull request to the ``main`` branch with a meaningful summary,
2. check that code changes are covered by tests, and all tests pass,
3. check that the documentation is up-to-date,
4. get an approving review.

Reviewers are requested automatically based on
``.github/CODEOWNERS``. One approval from any collaborator with write access
is enough to merge. If you review a pull request but want someone else to
review (part of) it as well, do not approve it: leave a comment and request a
review from that person instead.

Contribution policy
-------------------

We use AI coding tools ourselves, and we have no objection to contributors
using them.
What we need, with or without AI, is a human who understands the change,
stands behind it, and has put in the work to make it fit the project's
architecture, conventions, and style.
Reviewing a contribution takes real maintainer time, often more than writing
the change would have taken.
A contribution has to be worth more to the project than the time it takes to
review it.
To keep that balance, the following rules apply to all contributions
(code, documentation, issues, and comments).

Use of AI tools
~~~~~~~~~~~~~~~

1. **Disclose any use of AI.**
   State in the pull request or issue description which AI tools you used
   and for what, and which parts of the contribution are AI-generated
   (e.g., "implementation drafted with Claude Code and revised by hand,
   tests written manually").
   Using AI tools to understand the code or to debug does not need to be
   disclosed, nor does routine autocompletion; what matters is what ends up
   in the contribution.
   Pull requests with apparently undisclosed use of AI may be closed without
   review.

2. **You are the author, and you are responsible for the contribution.**
   Before submitting, you should have reviewed the change, understand what it
   does and why, and have run the relevant tests yourself.
   You are also responsible for ensuring that AI-generated content does not
   infringe third-party copyright and can be released under pyPESTO's
   BSD-3-Clause license.
   Reviews by AI tools are welcome in addition, but never replace the
   required human review.

3. **We talk to you, not to your agent.**
   You may use AI tools to draft the initial text of an issue or pull
   request, as long as you review it before posting and disclose it.
   In the discussion that follows, however, we expect to talk to you.
   Do not use AI tools to speak for you in review comments or discussions.
   They may help you present information, e.g., format a table or a minimal
   example, but the reasoning and the wording have to be your own.
   If it seems that review comments are answered by relaying them to an AI
   tool and pasting the reply back, we may stop reviewing and close the pull
   request.

Review capacity
~~~~~~~~~~~~~~~

4. **Discuss before you (or your agent) implement.**
   For anything beyond a small, obvious fix (as a rough guide: more than a
   few dozen lines, or a new feature), open an issue or comment on an
   existing one first, and wait for feedback from a maintainer.
   A small fix can go straight to a pull request; describe the bug there.
   Large pull requests that were not discussed beforehand are closed without
   review.
   This saves time on both sides: yours, if the change is not wanted; ours,
   if it is wanted but needs a different approach.

5. **Contributions have to be worth the review effort.**
   We close issues and pull requests whose benefit to the project does not
   justify the time it takes to review them, regardless of how they were
   produced (bug reports excepted, see below).
   This includes contributions that are mostly AI-generated and do not meet
   the quality standards described on this page.

6. **Bug reports are the exception.**
   We would rather have a rough bug report than none.
   Bug reports may be drafted with AI tools, as long as this is disclosed,
   you actually observed the problem, and you tell us how to reproduce it.
   AI-generated analyses of the cause are fine if marked as such, but they do
   not replace a reproducible example: a minimal problem or script we can
   run, preferably reduced to the bare minimum rather than your full model
   and data.
   Reports of problems nobody has observed are closed.
   This exception does not extend to feature requests, questions, or
   anything else that starts a discussion.

We are a small team and have to allocate the time we spend on reviews carefully.
If we closed your pull request with a link to this section, it is not a
judgement of you or your work; we have to prioritize.
We are glad to support anyone who wants to get involved for longer, brings
some background in the field, and is willing to familiarize themselves with
the code base; we are happy to point you to suitable issues.
If that is you, open an issue and tell us what you would like to work on.

Environment
-----------

If you contribute to the development of pyPESTO, install developer requirements
via::

    pip install -r requirements-dev.txt

This installs the tools described below.

Pre-commit hooks
~~~~~~~~~~~~~~~~

Firstly, this installs a `pre-commit <https://pre-commit.com/>`_ tool.
To add those hooks to the `.git` folder of your local clone such that they are
run on every commit, run::

    pre-commit install

When adding new hooks, consider manually running ``pre-commit run --all-files``
once as usually only the diff is checked. The configuration is specified in
``.pre-commit-config.yaml``.

Should it be necessary to perform commits without pre-commit verification,
use ``git commit --no-verify`` or the shortform ``-n``.

Tox
~~~

Secondly, this installs the virtual testing tool
`tox <https://tox.readthedocs.io/en/latest/>`_, which we use for all tests,
format and quality checks. Its configuration is specified in ``tox.ini``.
Environments are created and dependencies installed via
`uv <https://docs.astral.sh/uv/>`_ (through the
`tox-uv <https://github.com/tox-dev/tox-uv>`_ plugin) instead of
virtualenv/pip, which is installed automatically on the first ``tox`` run.
To run it locally, simply execute::

    tox [-e flake8,doc]

with optional ``-e`` options specifying the environments to run, see
``tox.ini`` for details.

GitHub Actions
--------------

For automatic continuous integration testing, we use GitHub Actions. All tests
are run there on pull requests and are required to pass. The configuration is
specified in ``.github/workflows/ci.yml``.

Documentation
-------------

To make pyPESTO easily usable, we try to provide good documentation,
including code annotation and usage examples.
The documentation is hosted at
`pypesto.readthedocs.io <https://pypesto.readthedocs.io>`_
and updated automatically on merges to the main branches.
To create the documentation locally, first install the requirements via::

    pip install .[doc]

and then compile the documentation via::

    cd doc
    make html

The documentation is then under ``doc/_build``.

Alternatively, the documentation can be compiled and tested via a single line::

    tox -e doc

When adding code, all modules, classes, functions, parameters, code blocks
should be properly documented.

For docstrings, we follow the numpy docstring standard.
Check
`here <https://github.com/numpy/numpy/blob/master/doc/HOWTO_DOCUMENT.rst.txt>`_
for a detailed explanation.

Unit tests
----------

Unit tests are located in the ``test`` folder. All files starting with
``test_`` contain tests and are automatically run on GitHub Actions.
Run them locally via e.g.::

    tox -e base

with ``base`` covering basic tests, but some parts (``optimize,petab,...``)
being in separate subfolders. This boils mostly down to e.g.::

    pytest test/base

You can also run only specific tests.

Unit tests can be written with `pytest <https://docs.pytest.org/en/latest/>`_
or `unittest <https://docs.python.org/3/library/unittest.html>`_.

Code changes should always be covered by unit tests.
It might not always be easy to test code which is based on random sampling,
but we still encourage general sanity and integration tests.
We highly encourage a
`test-driven development <http://en.wikipedia.org/wiki/Test-driven_development>`_
style.

PEP8
----

We try to respect the `PEP8 <https://www.python.org/dev/peps/pep-0008>`_
coding standards. We run `flake8 <https://flake8.pycqa.org>`_ as part of the
tests. The flake8 plugins used are specified in ``tox.ini`` and the flake8
configuration is given in ``.flake8``. You can run the checks locally via::

    tox -e flake8
