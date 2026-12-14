"""Unified IEEE manuscript pipeline: figure generation, table syncing, compilation, and PDF auditing."""

from __future__ import annotations

import argparse

from robot_intel.env_paths import project_root
from robot_intel.paper import (
    audit_pdf_pages,
    build_paper,
    generate_figures,
    package_arxiv_bundle,
    sync_tables,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate figures, sync LaTeX tables, and build IEEE paper.")
    parser.add_argument("--figures", action="store_true", help="Generate publication vector PDF figures.")
    parser.add_argument("--sync", action="store_true", help="Sync LaTeX tables and provenance macros from results/.")
    parser.add_argument("--build", action="store_true", help="Compile paper/main.tex with BibTeX.")
    parser.add_argument("--audit", action="store_true", help="Render PDF pages to PNG for visual auditing.")
    parser.add_argument("--check", action="store_true", help="Fail if any overfull hbox exceeds 6pt.")
    parser.add_argument("--arxiv", action="store_true", help="Package and verify isolated self-contained arXiv tarball.")
    parser.add_argument("--all", action="store_true", help="Run figures, sync, build, check, audit, and arXiv bundle.")
    parser.add_argument("--paper-dir", default="paper", help="Paper directory relative to repository root.")
    args = parser.parse_args(argv)

    run_figures = args.figures or args.all
    run_sync = args.sync or args.all
    run_build = args.build or args.all
    run_audit = args.audit or args.all
    run_check = args.check or args.all
    run_arxiv = args.arxiv or args.all

    if not any([run_figures, run_sync, run_build, run_audit, run_arxiv]):
        parser.print_help()
        return 0

    rc = 0
    if run_figures:
        rc |= int(generate_figures())
    if run_sync:
        rc |= int(sync_tables())
    if run_build:
        rc |= int(build_paper(paper_dir=args.paper_dir, check=run_check, audit_pages=run_audit))
    elif run_audit:
        pdir = (project_root() / args.paper_dir).resolve()
        rc |= int(audit_pdf_pages(pdir / "main.pdf", pdir))
    if run_arxiv and rc == 0:
        rc |= int(package_arxiv_bundle(paper_dir=args.paper_dir))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
