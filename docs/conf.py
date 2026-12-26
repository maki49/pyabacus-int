"""Build against the installed RI-enabled wheel, including its native modules."""

from importlib.metadata import version as package_version

project = "pyabacus-int"
author = "pyabacus-int contributors"
release = package_version(project)
extensions = ["sphinx.ext.autodoc", "sphinx.ext.napoleon"]
autodoc_member_order = "bysource"
autodoc_inherit_docstrings = False
napoleon_use_ivar = True
add_module_names = False
exclude_patterns = ["_build"]

# External NumPy type names in the signatures have no local API targets.
nitpick_ignore = [
    ("py:class", name) for name in (
        "numpy.ndarray", "numpy.float64", "numpy.dtype", "numpy.typing.NDArray",
        "numpy.typing.ArrayLike", "NDArray", "array_like",
    )
]

html_theme = "furo"
html_title = f"{project} {release}"
html_theme_options = {
    "source_repository": "https://github.com/maki49/pyabacus-int/",
    "source_branch": "main",
    "source_directory": "docs/",
}
