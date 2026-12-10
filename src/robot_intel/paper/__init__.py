"""Automated IEEE manuscript figure generation, LaTeX table syncing, and build auditing."""

from robot_intel.paper.builder import audit_pdf_pages, build_paper
from robot_intel.paper.figures import generate_figures
from robot_intel.paper.tables import sync_tables

__all__ = ["audit_pdf_pages", "build_paper", "generate_figures", "sync_tables"]
