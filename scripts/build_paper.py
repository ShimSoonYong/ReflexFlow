"""Cross-platform LaTeX compilation and strict warning audit for `paper/main.tex`."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

from robot_intel.env_paths import local_tex_bin, project_root


def _exe(tex_bin: Path, name: str) -> str:
    if os.name == "nt":
        cand = tex_bin / f"{name}.exe"
        if cand.exists():
            return str(cand)
    return str(tex_bin / name)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compile paper/main.tex and audit LaTeX warnings.")
    parser.add_argument("--paper-dir", default="paper", help="Directory containing main.tex.")
    parser.add_argument("--audit-pages", action="store_true", help="Render PDF pages to PNG after build.")
    parser.add_argument("--check", action="store_true", help="Fail if any overfull hbox exceeds 6pt.")
    args = parser.parse_args(argv)

    root = project_root()
    tex_bin = local_tex_bin(root)
    if tex_bin is None:
        print(
            "ERROR: No LaTeX toolchain found (checked local TinyTeX and system PATH for pdflatex).",
            file=sys.stderr,
        )
        return 1

    paper_dir = (root / args.paper_dir).resolve()
    tex_file = paper_dir / "main.tex"
    if not tex_file.exists():
        print(f"ERROR: Missing {tex_file}", file=sys.stderr)
        return 1

    env = os.environ.copy()
    env["PATH"] = f"{tex_bin}{os.pathsep}{env.get('PATH', '')}"

    pdflatex = [_exe(tex_bin, "pdflatex"), "-interaction=nonstopmode", "-halt-on-error", "main.tex"]
    bibtex = [_exe(tex_bin, "bibtex"), "main"]

    steps = [
        ("pdflatex (pass 1)", pdflatex),
        ("bibtex", bibtex),
        ("pdflatex (pass 2)", pdflatex),
        ("pdflatex (pass 3)", pdflatex),
    ]
    for label, cmd in steps:
        print(f"=== Running {label} ===", flush=True)
        proc = subprocess.run(
            cmd,
            cwd=paper_dir,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if proc.returncode != 0:
            print(proc.stdout[-3000:], file=sys.stderr)
            print(proc.stderr[-1000:], file=sys.stderr)
            print(f"FAILED during {label}", file=sys.stderr)
            return proc.returncode

    log_path = paper_dir / "main.log"
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    undef_cites = re.findall(r"LaTeX Warning: Citation .* undefined", log_text)
    undef_refs = re.findall(r"LaTeX Warning: Reference .* undefined", log_text)
    overfull = [float(x) for x in re.findall(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", log_text)]
    threshold = 6.0 if args.check else 10.0
    bad_overfull = [x for x in overfull if x > threshold]

    print(f"Compiled PDF: {paper_dir / 'main.pdf'} (tex_bin={tex_bin})")
    print(f"Undefined citations: {len(undef_cites)}")
    print(f"Undefined references: {len(undef_refs)}")
    print(f"Overfull hboxes (>{threshold:.0f}pt): {len(bad_overfull)} {bad_overfull[:10]}")

    if undef_cites or undef_refs:
        for w in undef_cites + undef_refs:
            print("  ", w, file=sys.stderr)
        return 1
    if args.check and bad_overfull:
        print(f"ERROR: Found {len(bad_overfull)} overfull hbox(es) > {threshold:.0f}pt in --check mode.", file=sys.stderr)
        return 1

    if args.audit_pages:
        audit_cmd = [
            sys.executable,
            str(root / "scripts" / "audit_pdf.py"),
            "--pdf",
            str(paper_dir / "main.pdf"),
            "--out-dir",
            str(paper_dir),
        ]
        rc = subprocess.run(audit_cmd, cwd=root, check=False).returncode
        if rc != 0:
            return rc

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
