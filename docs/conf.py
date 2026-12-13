"""Sphinx configuration for the meltax documentation."""
import meltax

project = "meltax"
copyright = "2026, UW Plasma group"
author = "UW Plasma group"
release = meltax.__version__
extensions = ["sphinx.ext.autodoc", "sphinx.ext.mathjax", "myst_parser"]
html_theme = "furo"
html_title = "meltax"
exclude_patterns = ["_build"]
autodoc_member_order = "bysource"
