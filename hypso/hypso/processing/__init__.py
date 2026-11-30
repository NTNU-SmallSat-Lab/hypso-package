"""Processing steps as functions from one product tree to the next level's.

The trees are :mod:`hypso.io.product`'s in-memory model; :class:`hypso.Product`
calls these functions. Each step records itself in ``metadata/processing``
(:mod:`hypso.io.provenance`) and leaves its input tree unchanged.
"""
from .capture import CaptureParams, capture_params, classify_capture_type
from .calibrate import l1a_to_l1b
from .georeference import georeference_l1b
from .toa import l1b_to_l1c, toa_reflectance
from .atmospheric import correct_atmosphere
from .bands import select_bands
from .l2b import derive, make_l2b, split_tool_products
