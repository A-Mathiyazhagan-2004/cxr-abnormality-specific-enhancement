"""Download the free (no-registration) external CXR datasets hosted by the U.S. National Library of Medicine.

  Indiana University CXR (Open-i)  -> F:/Indiana University CXR      multi-label (MeSH findings), ~0.25 GB
  Shenzhen Hospital CXR Set        -> F:/Shenzhen Hospital CXR Set   tuberculosis vs normal, ~3.8 GB
  Montgomery County CXR Set        -> F:/Montgomery County CXR Set   tuberculosis vs normal, ~0.6 GB

The NLM server exposes plain directory listings (index.html); this script walks them and mirrors the files.
Existing files with the correct size are skipped, so it can be re-run after an interruption.
"""
import os, re, sys, urllib.request

BASE = "https://data.lhncbc.nlm.nih.gov/public/"
JOBS = {
    "chest-xray/": "/mnt/f/Indiana University CXR",
    "Tuberculosis-Chest-X-ray-Datasets/Shenzhen-Hospital-CXR-Set/": "/mnt/f/Shenzhen Hospital CXR Set",
    "Tuberculosis-Chest-X-ray-Datasets/Montgomery-County-CXR-Set/": "/mnt/f/Montgomery County CXR Set",
}
ROW = re.compile(r"<a href='([^']+)'>[^<]*</a></td><td class='size'>([^<]+)</td>")


def listing(url):
    html = urllib.request.urlopen(url + "index.html", timeout=60).read().decode("utf-8", "replace")
    return ROW.findall(html)


def mirror(rel, dst):
    n = 0
    for href, size in listing(BASE + rel):
        if href.endswith("index.html"):
            n += mirror(rel + href[: -len("index.html")], os.path.join(dst, href[: -len("/index.html")]))
            continue
        if href.endswith("index.json") or href.startswith(("http", "/", "..")) or "/" in href:
            continue
        out = os.path.join(dst, href)
        if os.path.exists(out) and size.strip().isdigit() and os.path.getsize(out) == int(size):
            continue
        os.makedirs(dst, exist_ok=True)
        tmp = out + ".part"
        urllib.request.urlretrieve(BASE + rel + href, tmp)
        os.replace(tmp, out); n += 1
        if n % 50 == 0:
            print(f"  {dst}: {n} files", flush=True)
    return n


if __name__ == "__main__":
    for rel, dst in JOBS.items():
        if len(sys.argv) > 1 and sys.argv[1] not in dst:
            continue
        print("==", dst, flush=True)
        print("   downloaded", mirror(rel, dst), "files", flush=True)
