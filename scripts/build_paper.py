"""Compile paper/main.tex using the workspace-local TinyTeX toolchain and audit warnings."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

from robot_intel.env_paths import local_tex_bin, project_root


def main() -> int:
    root = project_root()
    tex_bin = local_tex_bin(root)
    if tex_bin is None:
        print("ERROR: Local TinyTeX not found under .local/.TinyTeX", file=sys.stderr)
        return 1

    paper_dir = root / "paper"
    tex_file = paper_dir / "main.tex"
    if not tex_file.exists():
        print(f"ERROR: Missing {tex_file}", file=sys.stderr)
        return 1

    env = os.environ.copy()
    env["PATH"] = f"{tex_bin}:{env.get('PATH', '')}"

    pdflatex = [str(tex_bin / "pdflatex"), "-interaction=nonstopmode", "-halt-on-error", "main.tex"]
    bibtex = [str(tex_bin / "bibtex"), "main"]

    steps = [
        ("pdflatex (pass 1)", pdflatex),
        ("bibtex", bibtex),
        ("pdflatex (pass 2)", pdflatex),
        ("pdflatex (pass 3)", pdflatex),
    ]
    for label, cmd in steps:
        print(f"=== Running {label} ===", flush=True)
        proc = subprocess.run(cmd, cwd=paper_dir, env=env, capture_output=True, text=True)
        if proc.returncode != 0:
            print(proc.stdout[-3000:], file=sys.stderr)
            print(proc.stderr[-1000:], file=sys.stderr)
            print(f"FAILED during {label}", file=sys.stderr)
            return proc.returncode

    log_path = paper_dir / "main.log"
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    undef_cites = re.findall(r"LaTeX Warning: Citation .* undefined", log_text)
    undef_refs = re.findall(r"LaTeX Warning: Reference .* undefined", log_text)
    overfull = re.findall(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", log_text)
    bad_overfull = [float(x) for x in overfull if float(x) > 10.0]

    print(f"Compiled PDF: {paper_dir / 'main.pdf'}")
    print(f"Undefined citations: {len(undef_cites)}")
    print(f"Undefined references: {len(undef_refs)}")
    print(f"Overfull hboxes (>10pt): {len(bad_overfull)} {bad_overfull[:10]}")
    if undef_cites or undef_refs:
        for w in undef_cites + undef_refs:
            print("  ", w)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
