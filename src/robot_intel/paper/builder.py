"""Cross-platform LaTeX compilation, strict warning audit, and PDF page rendering."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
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


def check_pdf_fonts(pdf_path: Path, tex_bin: Path | None = None) -> int:
    """Verify compiled PDF has zero Type-3 bitmap fonts and all fonts embedded (arXiv requirement)."""
    pdffonts_bin = _exe(tex_bin, "pdffonts") if tex_bin is not None else (shutil.which("pdffonts") or "pdffonts")
    if tex_bin is not None and not Path(pdffonts_bin).exists():
        pdffonts_bin = shutil.which("pdffonts") or ""
    if not pdffonts_bin:
        print("WARNING: pdffonts not found; skipping PDF font embedding check.", file=sys.stderr)
        return 0
    proc = subprocess.run([pdffonts_bin, str(pdf_path)], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        print(proc.stderr or proc.stdout, file=sys.stderr)
        return proc.returncode
    lines = [ln for ln in proc.stdout.splitlines()[2:] if ln.strip()]
    type3 = [ln for ln in lines if "Type 3" in ln]
    unembedded = [ln for ln in lines if not re.search(r"\byes\b\s+\byes\b|\byes\b\s+\bno\b", ln)]
    print(f"PDF fonts checked: {len(lines)}, Type-3: {len(type3)}, Unembedded: {len(unembedded)}")
    if type3 or unembedded:
        for bad in type3 + unembedded:
            print("  FONT ERROR:", bad, file=sys.stderr)
        return 1
    return 0


def package_arxiv_bundle(
    *,
    paper_dir: str | Path = "paper",
    out_tar: str | Path | None = None,
    root: Path | None = None,
) -> int:
    """Package minimal self-contained arXiv source tarball and verify clean isolated compilation."""
    repo = (root or project_root()).resolve()
    pdir = (repo / paper_dir).resolve()
    tex_file = pdir / "main.tex"
    bbl_file = pdir / "main.bbl"
    pdf_file = pdir / "main.pdf"
    if not tex_file.exists() or not bbl_file.exists() or not pdf_file.exists():
        print("ERROR: Build paper first (`scripts/paper.py --build`) before packaging arXiv bundle.", file=sys.stderr)
        return 1

    tex_text = tex_file.read_text(encoding="utf-8")
    first_lines = "\n".join(tex_text.splitlines()[:5])
    if r"\pdfoutput=1" not in first_lines:
        print("ERROR: main.tex must include \\pdfoutput=1 within the first 5 lines for arXiv.", file=sys.stderr)
        return 1

    tex_bin = local_tex_bin(repo)
    if check_pdf_fonts(pdf_file, tex_bin=tex_bin) != 0:
        return 1

    inputs = re.findall(r"\\input\{([^}]+)\}", tex_text)
    figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex_text)
    rel_files = ["main.tex", "main.bbl", *sorted(set(inputs)), *sorted(set(figs))]

    missing = [rel for rel in rel_files if not (pdir / rel).exists()]
    if missing:
        print(f"ERROR: Missing referenced manuscript files: {missing}", file=sys.stderr)
        return 1

    tar_path = (Path(out_tar) if out_tar else (pdir / "arxiv_submission.tar.gz")).resolve()
    with tarfile.open(tar_path, "w:gz") as tf:
        for rel in rel_files:
            arcname = rel.replace("\\", "/")
            tf.add(pdir / rel, arcname=arcname)
    size_mb = tar_path.stat().st_size / (1024 * 1024)
    print(f"Packaged arXiv bundle: {tar_path} ({len(rel_files)} files, {size_mb:.2f} MB)")

    if tex_bin is None:
        print("WARNING: No LaTeX binary found; skipping isolated arXiv compile test.", file=sys.stderr)
        return 0

    env = os.environ.copy()
    env["PATH"] = f"{tex_bin}{os.pathsep}{env.get('PATH', '')}"
    pdflatex = [_exe(tex_bin, "pdflatex"), "-interaction=nonstopmode", "-halt-on-error", "main.tex"]
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        with tarfile.open(tar_path, "r:gz") as tf:
            tf.extractall(tmp_path, filter="data")
        for pass_idx in (1, 2):
            proc = subprocess.run(
                pdflatex,
                cwd=tmp_path,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            if proc.returncode != 0:
                print(proc.stdout[-3000:], file=sys.stderr)
                print(f"ERROR: Isolated arXiv pdflatex pass {pass_idx} failed.", file=sys.stderr)
                return proc.returncode
        iso_log = (tmp_path / "main.log").read_text(encoding="utf-8", errors="replace")
        undef_c = re.findall(r"LaTeX Warning: Citation .* undefined", iso_log)
        undef_r = re.findall(r"LaTeX Warning: Reference .* undefined", iso_log)
        if undef_c or undef_r:
            print(f"ERROR: Isolated arXiv build has undefined cites/refs: {undef_c + undef_r}", file=sys.stderr)
            return 1
    print("Isolated arXiv compilation (2x pdflatex without bibtex): PASSED (0 undefined cites/refs)")
    return 0
