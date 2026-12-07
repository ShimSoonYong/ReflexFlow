"""Render compiled LaTeX PDF pages to PNG using local pypdfium2 for visual inspection."""

from __future__ import annotations

import argparse
from pathlib import Path

import pypdfium2 as pdfium


def main() -> None:
    parser = argparse.ArgumentParser(description="Render PDF pages to PNG for visual auditing.")
    parser.add_argument("--pdf", default="paper/main.pdf", help="Input PDF path.")
    parser.add_argument("--out-dir", default="paper", help="Output directory for page PNGs.")
    parser.add_argument("--scale", type=float, default=2.0, help="Render scale (2.0 = ~144 DPI).")
    args = parser.parse_args()

    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    doc = pdfium.PdfDocument(str(pdf_path))
    print(f"PDF page count: {len(doc)}")
    for idx in range(len(doc)):
        page = doc[idx]
        bitmap = page.render(scale=args.scale)
        pil_img = bitmap.to_pil()
        out_path = out_dir / f"page_{idx + 1:02d}.png"
        pil_img.save(out_path)
        print(f"Rendered {out_path} ({pil_img.size[0]}x{pil_img.size[1]})")


if __name__ == "__main__":
    main()
