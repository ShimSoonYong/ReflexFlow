"""Automated IEEE manuscript figure generation, LaTeX table syncing, and build auditing."""

from reflex_flow.paper.builder import audit_pdf_pages, build_paper, check_pdf_fonts, package_arxiv_bundle
from reflex_flow.paper.figures import generate_figures
from reflex_flow.paper.tables import sync_tables

__all__ = [
    "audit_pdf_pages",
    "build_paper",
    "check_pdf_fonts",
    "generate_figures",
    "package_arxiv_bundle",
    "sync_tables",
]
