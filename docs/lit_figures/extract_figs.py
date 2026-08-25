from pathlib import Path
import pymupdf

base = Path(__file__).resolve().parent
pdfs = {
    "imani2025.pdf": "imani",
    "lundberg2017.pdf": "lundberg",
    "ribeiro2016.pdf": "ribeiro",
    "yao2023.pdf": "yao",
    "chen2016.pdf": "chen",
    "prokhorenkova2018.pdf": "catboost",
}

for pdf_name, prefix in pdfs.items():
    pdf_path = base / pdf_name
    if not pdf_path.exists() or pdf_path.stat().st_size < 10000:
        print("skip", pdf_name)
        continue
    doc = pymupdf.open(pdf_path)
    print(f"\n==== {pdf_name} pages={doc.page_count}")
    img_count = 0
    for i, page in enumerate(doc):
        # render page preview for first 8 pages
        if i < 8:
            pix = page.get_pixmap(dpi=80)
            preview = base / f"{prefix}_page{i+1}.png"
            pix.save(str(preview))
        images = page.get_images(full=True)
        for j, img in enumerate(images):
            xref = img[0]
            try:
                info = doc.extract_image(xref)
            except Exception as e:
                print("  extract fail", i + 1, j, e)
                continue
            w, h = info.get("width", 0), info.get("height", 0)
            if w < 200 or h < 120:
                continue
            ext = info.get("ext", "png")
            out = base / f"{prefix}_p{i+1}_{j}.{ext}"
            out.write_bytes(info["image"])
            img_count += 1
            print(f"  img page{i+1} #{j} {w}x{h} -> {out.name}")
    print("  extracted", img_count)
