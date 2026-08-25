from pathlib import Path
from shutil import copy2
from PIL import Image, ImageOps

BASE = Path(__file__).resolve().parent
OUT = BASE / "cropped"
OUT.mkdir(exist_ok=True)

# Figure 2.1: Imani 2025 Figure 1 PRISMA (clean embedded extract)
copy2(BASE / "imani_p6_0.jpeg", OUT / "fig_2_1_imani2025_prisma.jpeg")

# Figure 2.2: Imani 2025 Figure 12 taxonomy, no journal header
im = Image.open(BASE / "imani2025_hi_p13.png")
tax = im.crop((35, 115, 1125, 678))
# add a little white padding so the tree is not flush to the edge
tax = ImageOps.expand(tax, border=12, fill="white")
tax.save(OUT / "fig_2_2_imani2025_taxonomy.png")

# Figure 2.3: Ribeiro 2016 Figure 3 toy LIME example (clean extract)
lime = Image.open(BASE / "ribeiro_p4_0.png")
lime = ImageOps.expand(lime, border=8, fill="white")
lime.save(OUT / "fig_2_3_ribeiro2016_lime.png")

# Figure 2.4: Yao et al. 2023 Figure 1 ReAct comparison, no ICLR header, no cut caption
yao = Image.open(BASE / "yao2023_hi_p2.png")
# inspect a few bottoms
for y1 in (788, 798, 808, 818):
    yao.crop((55, 98, 1135, y1)).save(OUT / f"react_final_{y1}.png")

print("final candidates written")
for p in [
    OUT / "fig_2_1_imani2025_prisma.jpeg",
    OUT / "fig_2_2_imani2025_taxonomy.png",
    OUT / "fig_2_3_ribeiro2016_lime.png",
]:
    print(p.name, Image.open(p).size)
