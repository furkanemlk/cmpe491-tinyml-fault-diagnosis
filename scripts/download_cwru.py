"""Download official CWRU healthy + outer-race drive-end MAT files.

Downloads all outer-race entries in the 48 kHz table, and 4 normal records.
Cached files have a recorded SHA256 and their original link label.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import subprocess
from urllib.parse import urljoin, urlparse

BASE = "https://engineering.case.edu"


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.href = None
        self.text = []
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self.href = dict(attrs).get("href")
            self.text = []

    def handle_data(self, data):
        if self.href:
            self.text.append(data)

    def handle_endtag(self, tag):
        if tag == "a" and self.href:
            self.links.append((self.href, "".join(self.text).strip()))
            self.href = None


def fetch(url, dest):
    if dest.exists() and dest.stat().st_size > 1024:
        return
    tmp = dest.with_suffix(dest.suffix + ".partial")
    subprocess.run(["/usr/bin/curl", "-L", "--fail", "--silent", "--show-error",
                    "--retry", "2", "--continue-at", "-", "--connect-timeout", "30", "--max-time", "1200",
                    url, "-o", str(tmp)], check=True)
    tmp.replace(dest)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/raw/cwru")
    parser.add_argument("--quick", action="store_true", help="Only 0.007-inch outer race at 6 o'clock, all 4 loads")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for slug, label in [("normal-baseline-data", 0), ("48k-drive-end-bearing-fault-data", 1)]:
        page = out / (slug + ".html")
        fetch(BASE + "/bearingdatacenter/" + slug, page)
        links = Links()
        links.feed(page.read_text())
        for href, title in links.links:
            if ".mat" not in href or (label == 1 and not title.startswith("OR")):
                continue
            if label == 1 and args.quick and not title.startswith("OR007@6_"):
                continue
            url = urljoin(BASE, href)
            if urlparse(url).hostname != "engineering.case.edu":
                raise ValueError("Unexpected download host")
            name = Path(urlparse(url).path).name
            records.append({"url": url, "file": name, "label": label,
                            "original_label": title, "source_page": BASE + "/bearingdatacenter/" + slug})
    def download(row):
        dest = out / row["file"]
        fetch(row["url"], dest)
        row["sha256"] = hashlib.sha256(dest.read_bytes()).hexdigest()
        row["bytes"] = dest.stat().st_size
        print(row["original_label"], row["file"], row["bytes"], flush=True)
        return row
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(download, records))
    (out / "manifest.json").write_text(json.dumps(results, indent=2))
    print(f"Downloaded {len(results)} files. Manifest: {out / 'manifest.json'}")


if __name__ == "__main__":
    main()
