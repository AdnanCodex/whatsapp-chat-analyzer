"""Streamlit frontend smoke tests (no live server is started).

* ``streamlit_app.py`` compiles (``py_compile``).
* Its module-level imports resolve: it is imported in a subprocess
  with a timeout, so a hanging import fails the test instead of the suite.
  Importing in bare mode only emits Streamlit "missing ScriptRunContext"
  warnings; exit code 0 is what matters.
"""

import py_compile
import subprocess
import sys

import pytest

from conftest import ROOT, STREAMLIT_APP


def test_streamlit_app_compiles():
    assert STREAMLIT_APP.exists()
    py_compile.compile(str(STREAMLIT_APP), doraise=True)


def test_streamlit_app_imports_resolve_in_subprocess():
    code = (
        "import sys; sys.path.insert(0, %r); "
        "import streamlit_app; print('streamlit_app imported')" % str(ROOT)
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert "streamlit_app imported" in result.stdout
