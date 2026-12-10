"""Cross-platform LaTeX compilation, strict warning audit, and PDF page rendering."""

from __future__ import annotations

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


def audit_pdf_pages(pdf_path: Path, out_dir: Path, *, scale: float = 2.0) -> int:
    """Render compiled PDF pages to PNG via pypdfium2 for visual inspection."""
    import pypdfium2 as pdfium

    if not pdf_path.exists():
        print(f"ERROR: PDF not found: {pdf_path}", file=sys.stderr)
        return 1
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = pdfium.PdfDocument(str(pdf_path))
    print(f"PDF page count: {len(doc)}")
    for idx in range(len(doc)):
        pil_img = doc[idx].render(scale=scale).to_pil()
        out_path = out_dir / f"page_{idx + 1:02d}.png"
        pil_img.save(out_path)
        print(f"Rendered {out_path} ({pil_img.size[0]}x{pil_img.size[1]})")
    return 0


def build_paper(
    *,
    paper_dir: str | Path = "paper",
    check: bool = False,
    audit_pages: bool = False,
    root: Path | None = None,
) -> int:
    """Compile paper/main.tex with BibTeX and enforce warning/overfull thresholds."""
    repo = (root or project_root()).resolve()
    tex_bin = local_tex_bin(repo)
    if tex_bin is None:
        print("ERROR: No LaTeX toolchain found (checked TinyTeX and PATH for pdflatex).", file=sys.stderr)
        return 1

    pdir = (repo / paper_dir).resolve()
    tex_file = pdir / "main.tex"
    if not tex_file.exists():
        print(f"ERROR: Missing {tex_file}", file=sys.stderr)
        return 1

    env = os.environ.copy()
    env["PATH"] = f"{tex_bin}{os.pathsep}{env.get('PATH', '')}"
    pdflatex = [_exe(tex_bin, "pdflatex"), "-interaction=nonstopmode", "-halt-on-error", "main.tex"]
    bibtex = [_exe(tex_bin, "bibtex"), "main"]

    for label, cmd in [
        ("pdflatex (pass 1)", pdflatex),
        ("bibtex", bibtex),
        ("pdflatex (pass 2)", pdflatex),
        ("pdflatex (pass 3)", pdflatex),
    ]:
        print(f"=== Running {label} ===", flush=True)
        proc = subprocess.run(
            cmd,
            cwd=pdir,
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

    log_text = (pdir / "main.log").read_text(encoding="utf-8", errors="replace")
    undef_cites = re.findall(r"LaTeX Warning: Citation .* undefined", log_text)
    undef_refs = re.findall(r"LaTeX Warning: Reference .* undefined", log_text)
    overfull = [float(x) for x in re.findall(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", log_text)]
    threshold = 6.0 if check else 10.0
    bad_overfull = [x for x in overfull if x > threshold]

    print(f"Compiled PDF: {pdir / 'main.pdf'} (tex_bin={tex_bin})")
    print(f"Undefined citations: {len(undef_cites)}")
    print(f"Undefined references: {len(undef_refs)}")
    print(f"Overfull hboxes (>{threshold:.0f}pt): {len(bad_overfull)} {bad_overfull[:10]}")

    if undef_cites or undef_refs:
        for w in undef_cites + undef_refs:
            print("  ", w, file=sys.stderr)
        return 1
    if check and bad_overfull:
        print(f"ERROR: Found {len(bad_overfull)} overfull hbox(es) > {threshold:.0f}pt.", file=sys.stderr)
        return 1
    if audit_pages:
        return audit_pdf_pages(pdir / "main.pdf", pdir)
    return 0
