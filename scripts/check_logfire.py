"""Guard Logfire observability coverage on the agent's LangGraph node functions.

Each node function in `rag_app.agent.nodes` (see `rag_app/agent/README.md`)
is one step of the graph and the main place to look when something goes
wrong -- routing, retrieval, conversation, or final generation. The
convention (see recent history on this project) is that every node opens a
`logfire.span(...)` for timing/tracing and emits at least one
`logfire.info(...)` *inside* that span so its outcome shows up nested under
it in the Logfire dashboard, not floating after the span already closed.

This can't be inferred generically -- an arbitrary helper function has no
logging obligation, and requiring span+info on every function in the repo
would be noise, not signal. So, the same approach as REQUIRED_README_DIRS in
check_docs.py: REQUIRED_NODE_FUNCTIONS is an explicit list of (file,
function name) pairs that must carry this pattern, maintained by hand. Add
a new node to this list in the same change that adds it.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_NODES_DIR = PROJECT_ROOT / "rag_app" / "agent" / "nodes"

# (file, function name). Retrieve/converse's node functions are nested
# inside their build_*_node() factory -- ast.walk() below finds a function
# by name regardless of nesting depth, so that's transparent here.
REQUIRED_NODE_FUNCTIONS: list[tuple[Path, str]] = [
    (_NODES_DIR / "guard_input.py", "guard_input_node"),
    (_NODES_DIR / "guard_output.py", "guard_output_node"),
    (_NODES_DIR / "reader.py", "reader_node"),
    (_NODES_DIR / "retrieve.py", "retrieve_node"),
    (_NODES_DIR / "grade_context.py", "grade_context_node"),
    (_NODES_DIR / "converse.py", "converse_node"),
    (_NODES_DIR / "format_reply.py", "format_reply_node"),
]


def _is_logfire_call(node: ast.expr, attr: str) -> bool:
    """Return whether node is a call to logfire.<attr>(...)."""

    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == attr
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "logfire"
    )


def _find_function(tree: ast.Module, name: str) -> ast.FunctionDef | None:
    """Return the function def named name, however deeply it's nested."""

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    return None


def _check_function(func: ast.FunctionDef) -> list[str]:
    """Return a problem per missing span, missing info, or misplaced info."""

    has_span = False
    has_info = False
    dangling_info_lines: list[int] = []

    def walk(node: ast.AST, in_span: bool) -> None:
        nonlocal has_span, has_info

        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                # A nested function is its own logging unit; its body
                # neither satisfies nor violates this function's coverage.
                continue

            if isinstance(child, ast.With):
                span_here = any(
                    _is_logfire_call(item.context_expr, "span") for item in child.items
                )
                has_span = has_span or span_here
                walk(child, in_span or span_here)
                continue

            if _is_logfire_call(child, "info"):
                has_info = True
                if not in_span:
                    dangling_info_lines.append(child.lineno)

            walk(child, in_span)

    walk(func, False)

    problems = []
    if not has_span:
        problems.append("no logfire.span(...) -- add one so this step is traceable")
    if not has_info:
        problems.append(
            "no logfire.info(...) -- add one so its outcome is visible in logs"
        )
    problems.extend(
        f"line {lineno}: logfire.info(...) is not nested inside its "
        "logfire.span(...) block"
        for lineno in dangling_info_lines
    )
    return problems


def check_required_node_functions() -> list[str]:
    """Return an error message per node function missing span/info coverage."""

    errors: list[str] = []

    for path, function_name in REQUIRED_NODE_FUNCTIONS:
        rel = path.relative_to(PROJECT_ROOT)
        if not path.is_file():
            errors.append(f"{rel}: file not found")
            continue

        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        func = _find_function(tree, function_name)
        if func is None:
            errors.append(f"{rel}: function {function_name!r} not found")
            continue

        errors.extend(
            f"{rel}:{func.lineno} ({function_name}): {problem}"
            for problem in _check_function(func)
        )

    return errors


def main() -> int:
    """Fail if any required node function is missing span/info coverage."""

    errors = check_required_node_functions()

    if errors:
        for error in errors:
            print(f"error: {error}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
