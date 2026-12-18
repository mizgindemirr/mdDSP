# Sphinx configuration for the mdDSP documentation.
#
# Build (with the extension importable, e.g. PYTHONPATH=build/python):
#   python -m sphinx -b html docs build/docs
# The C++ reference is generated separately by Doxygen (Doxyfile at the
# repository root) into build/doxygen/html.

import os
import sys

project = "mdDSP"
author = "Mizgin Demir"
copyright = "2026, Mizgin Demir (MIT License)"
release = "0.9.0"

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
]
source_suffix = {".md": "markdown", ".rst": "restructuredtext"}
root_doc = "index"
myst_enable_extensions = ["dollarmath", "amsmath", "colon_fence"]
myst_heading_anchors = 3
exclude_patterns = [
    "performance/data/**", "audit/data/**", "_build", "Thumbs.db",
    'audit/phase9-architecture-audit.md',
    'audit/phase9-memory-safety.md',
    'audit/phase9-numerical-validation.md',
    'audit/phase9-performance-validation.md',
    'audit/phase9-research-validation.md',
    'audit/phase9.8-safety-correctness.md',
    'math/differentiable-dsp.md',
    'performance/phase1-report.md',
    'performance/phase2-report.md',
    'performance/phase4-report.md',
    'phase9-final-validation.md',
    'phase9-report.md',
]
# Treat unresolved cross-references as documentation build warnings.
suppress_warnings = []
autodoc_member_order = "bysource"
autodoc_typehints = "description"
html_theme = "alabaster"
html_title = "mdDSP"
