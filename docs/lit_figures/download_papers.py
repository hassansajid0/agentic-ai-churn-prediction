from pathlib import Path
import urllib.request

out = Path(__file__).resolve().parent
out.mkdir(parents=True, exist_ok=True)

urls = {
    "ahmad2019.pdf": "https://journalofbigdata.springeropen.com/content/pdf/10.1186/s40537-019-0191-6.pdf",
    "ahmad2019b.pdf": "https://link.springer.com/content/pdf/10.1186/s40537-019-0191-6.pdf",
    "imani2025.pdf": "https://mdpi-res.com/d_attachment/make/make-07-00105/article_deploy/make-07-00105.pdf?version=1758460000",
    "imani2025b.pdf": "https://www.mdpi.com/2504-4990/7/3/105/pdf",
    "lundberg2017.pdf": "https://proceedings.neurips.cc/paper_files/paper/2017/file/8a20a8621978632d76c43dfd28b67767-Paper.pdf",
    "ribeiro2016.pdf": "https://arxiv.org/pdf/1602.04938.pdf",
    "chen2016.pdf": "https://arxiv.org/pdf/1603.02754.pdf",
    "yao2023.pdf": "https://arxiv.org/pdf/2210.03629.pdf",
    "chawla2002.pdf": "https://www.jair.org/index.php/jair/article/download/10302/24568",
    "prokhorenkova2018.pdf": "https://arxiv.org/pdf/1706.09516.pdf",
}

headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Accept": "application/pdf,*/*",
}

for name, url in urls.items():
    dest = out / name
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read()
        dest.write_bytes(data)
        print(f"OK {name} {len(data)} {resp.headers.get_content_type()}")
    except Exception as e:
        print(f"FAIL {name} {e}")
