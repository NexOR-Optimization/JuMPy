"""Compiled NexOR backend: ``import jumpy.nexor as jp``.

Importing this module does not initialize Julia.
"""

from jumpy import *  # Re-export the common modeling API.
from jumpy import _facade
from jumpy.model import Model as _Model


class _NexORModel(_Model):
    def write_mof(self, filename) -> None:
        """Write the problem to a MathOptFormat (.mof.json) file."""
        self._require_open()
        self._ops._model_file("jumpy_write_mof", filename, "write MathOptFormat")

    def load_solution(self, filename) -> None:
        """Load NexOR solution JSON for the unchanged model exported by write_mof."""
        self._require_open()
        self._ops._model_file("jumpy_load_solution", filename, "load solution")


_facade.install(globals(), "nexor", model_base=_NexORModel)
