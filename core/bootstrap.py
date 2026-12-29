"""Process defaults the entry points apply before litellm is imported.

litellm downloads its model-price map on import. Behind a proxy that re-signs HTTPS
that download fails after several slow retries and prints warnings, and the bundled
copy is used anyway. Entry points therefore default ``LITELLM_LOCAL_MODEL_COST_MAP``
to the bundled map; a value already in the process environment always wins, so
``LITELLM_LOCAL_MODEL_COST_MAP=False`` opts back into the remote map.

This is a third-party variable, not a ``Settings`` field, and it must be set before
the first litellm import: entry points import this module first. The library itself
never imports it, so an embedding host keeps its own environment.
"""

from __future__ import annotations

import os

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
