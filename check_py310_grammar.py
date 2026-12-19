"""Check that every Python file parses under the Python 3.10 grammar.

The package declares `requires-python = ">=3.10"`, but f-strings with
multi-line expressions only became legal in Python 3.12 (PEP 701). A script
that uses one works on the development machine and breaks for 3.10 and 3.11
users. This check parses every tracked source file with the 3.10 feature
version so that mistake fails in CI instead of at install time.

Exit code 0 means every file is valid on 3.10.
"""

import ast
import pathlib
import sys

SKIP_DIRS = {'.git', 'experiments', 'build', 'dist', '__pycache__'}


def main():
    root = pathlib.Path(__file__).resolve().parent
    problems = []
    checked = 0
    for path in sorted(root.rglob('*.py')):
        if SKIP_DIRS & set(path.parts):
            continue
        checked += 1
        source = path.read_text(encoding='utf-8')
        try:
            ast.parse(source, filename=str(path), feature_version=(3, 10))
        except SyntaxError as exc:
            problems.append(f"{path.relative_to(root)}: {exc}")
    if problems:
        print("Files that are not valid Python 3.10:")
        for line in problems:
            print("  " + line)
        return 1
    print(f"ok: {checked} files parse under the Python 3.10 grammar")
    return 0


if __name__ == '__main__':
    sys.exit(main())
