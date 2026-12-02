"""Select a league's data dependencies for the static build."""

from pathlib import Path
import re
import sys


def main():
    requirements = Path(sys.argv[1]).read_text(encoding="utf-8-sig").splitlines()
    for requirement in requirements:
        if re.match(r"\s*streamlit\b", requirement, re.IGNORECASE):
            continue
        yield re.sub(r"^(pitch-oracle-core)\[(?:consumer|runtime)\](?=\s*@)", r"\1", requirement)


if __name__ == "__main__":
    print("\n".join(main()))
