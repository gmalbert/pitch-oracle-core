"""Compile legacy page declarations against the static snapshot interface."""

import ast
from contextlib import contextmanager
from functools import cache
from importlib.abc import MetaPathFinder
from importlib.machinery import PathFinder, SourceFileLoader
from pathlib import Path
import sys


class PageImports(ast.NodeTransformer):
    def visit_Import(self, node):
        for alias in node.names:
            if alias.name == "streamlit":
                alias.asname = alias.asname or alias.name
                alias.name = "snapshot_ui"
        return node


@cache
def compile_page(path):
    tree = ast.parse(Path(path).read_bytes(), filename=path)
    return compile(PageImports().visit(tree), path, "exec", dont_inherit=True)


def run_page(path):
    filename = str(path)
    namespace = {"__file__": filename, "__name__": "__main__"}
    exec(compile_page(filename), namespace)
    return namespace


class PageLoader(SourceFileLoader):
    def get_code(self, fullname):
        # Keep the original source and bytecode cache intact.
        return compile_page(self.path)


class PageFinder(MetaPathFinder):
    def __init__(self, consumer):
        self.consumer = consumer

    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".", 1)[0] == "streamlit":
            raise ModuleNotFoundError("The React builder cannot load Streamlit", name=fullname)
        spec = PathFinder.find_spec(fullname, path)
        if spec and isinstance(spec.loader, SourceFileLoader):
            origin = Path(spec.origin).resolve()
            if origin.is_relative_to(self.consumer) or fullname.split(".", 1)[0] == "pitch_oracle_core":
                spec.loader = PageLoader(fullname, spec.origin)
                return spec
        return None


@contextmanager
def page_sources(consumer):
    finder = PageFinder(consumer)
    sys.meta_path.insert(0, finder)
    try:
        yield
    finally:
        sys.meta_path.remove(finder)
