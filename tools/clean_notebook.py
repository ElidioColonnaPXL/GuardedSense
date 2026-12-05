"""Make a course notebook safe to publish.

Drops cells that upload to the HTB evaluation portal or print a flag, blanks lab IP addresses
and removes execution counts noise. Usage:

    python tools/clean_notebook.py IN.ipynb OUT.ipynb
"""

import re
import sys

import nbformat

DROP = re.compile(r"HTB\{|/api/upload|Evaluation Portal|for the Flag", re.I)
IP = re.compile(r"\b10\.\d{1,3}\.\d{1,3}\.\d{1,3}\b")


def cell_text(cell) -> str:
    parts = [cell.source]
    for out in cell.get("outputs", []):
        parts.append(str(out.get("text", "")))
        parts.append(str(out.get("data", {}).get("text/plain", "")))
    return "\n".join(parts)


def clean(nb):
    nb.cells = [c for c in nb.cells if not DROP.search(cell_text(c))]
    while nb.cells and nb.cells[-1].cell_type == "code" and not nb.cells[-1].source.strip():
        nb.cells.pop()
    for c in nb.cells:
        c.source = IP.sub("<VM-IP>", c.source)
        for out in c.get("outputs", []):
            if "text" in out:
                out["text"] = IP.sub("<VM-IP>", out["text"])
            # local paths in nltk download logs
            if "text" in out:
                out["text"] = re.sub(r"/home/[^/\s]+/", "~/", out["text"])
    nb.metadata.pop("widgets", None)
    return nb


def main(src: str, dst: str) -> None:
    nb = nbformat.read(src, as_version=4)
    nbformat.write(clean(nb), dst)
    text = open(dst).read()
    assert not re.search(r"HTB\{", text), "flag still present"
    print(f"{src} -> {dst}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
