"""
Startpoint
==========

Methods for selecting points that can be used as startpoints
for multi-start optimization.
Startpoint methods can be implemented by deriving from
:class:`pypesto.startpoint.StartpointMethod`.
"""

from .base import (
    CheckedStartpoints,
    FunctionStartpoints,
    NoStartpoints,
    StartpointMethod,
    to_startpoint_method,
    validate_startpoints,
)
from .latin_hypercube import LatinHypercubeStartpoints, latin_hypercube
from .prior import PriorStartpoints
from .uniform import UniformStartpoints, uniform
