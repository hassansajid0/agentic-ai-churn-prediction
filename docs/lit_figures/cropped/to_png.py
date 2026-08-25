from pathlib import Path
from PIL import Image

CROPPED = Path(__file__).resolve().parent

pairs = [
    ("fig_2_1_imani2025_prisma.jpeg", "fig_2_1_imani2025_prisma.png"),
    ("fig_2_2_imani2025_taxonomy.png", "fig_2_2_imani2025_taxonomy.png"),
    ("lime_340.png", "fig_2_3_ribeiro2016_lime.png"),
    ("react_final_798.png", "fig_2_4_yao2023_react.png"),
]

for src_name, dst_name in pairs:
    src = CROPPED / src_name
    dst = CROPPED / dst_name
    im = Image.open(src).convert("RGB")
    im.save(dst, format="PNG")
    print(dst_name, im.size, dst.stat().st_size)
