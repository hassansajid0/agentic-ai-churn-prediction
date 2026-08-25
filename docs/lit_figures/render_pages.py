import pymupdf
from pathlib import Path

base = Path(__file__).resolve().parent
pairs = [
    ("imani2025.pdf", [13, 14, 15, 16, 20, 21]),
    ("lundberg2017.pdf", [2, 3, 4]),
    ("yao2023.pdf", [1, 2, 3]),
    ("ribeiro2016.pdf", [3, 4]),
]
for name, pages in pairs:
    doc = pymupdf.open(base / name)
    stem = name.replace(".pdf", "")
    for pn in pages:
        if pn - 1 < doc.page_count:
            pix = doc[pn - 1].get_pixmap(dpi=140)
            out = base / f"{stem}_hi_p{pn}.png"
            pix.save(str(out))
            print("saved", out.name, pix.width, pix.height)
