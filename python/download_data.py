"""Download the datasets of the paper into data/ (PARITY_DATA_DIR).

    python download_data.py [benchmark] [large] [s-br twitter gplus]   (default: everything)

benchmark  the six datasets of Haddadan et al. (WSDM 2021) with their partition R/B, from the
           Google Drive folder linked by the authors (https://github.com/CriMenghini/RePBubLik).
           Needs the package gdown. Each dataset is a folder data/<topic>/ with
           clickstream_weighted_edges.tsv, <topic>_red_pre_labeled_nodes.tsv and
           <topic>_blue_pre_labeled_nodes.tsv. If the download fails, download the folder by
           hand and place the six topic folders in data/.
s-br       soc-brightkite from the Network Repository (header lines removed)
twitter    twitter_combined from SNAP
gplus      gplus_combined from SNAP
large      the three large graphs; written to data/large/
"""
import gzip
import io
import os
import shutil
import sys
import tempfile
import urllib.request
import zipfile

from datasets import BENCHMARK, DATA_DIR, LARGE

DRIVE_FOLDER = "https://drive.google.com/drive/folders/18XEFWgdx50lSlRY5EtnOzYToQt0j9f4W"
URLS = {
    "soc-brightkite": "https://nrvis.com/download/data/soc/soc-brightkite.zip",
    "twitter_combined": "https://snap.stanford.edu/data/twitter_combined.txt.gz",
    "gplus_combined": "https://snap.stanford.edu/data/gplus_combined.txt.gz",
}
ALIASES = {"s-br": "soc-brightkite", "twitter": "twitter_combined", "gplus": "gplus_combined"}


def benchmark_present(topic):
    folder = os.path.join(DATA_DIR, topic)
    files = ["clickstream_weighted_edges.tsv", topic + "_red_pre_labeled_nodes.tsv",
             topic + "_blue_pre_labeled_nodes.tsv"]
    return all(os.path.exists(os.path.join(folder, f)) for f in files)


def download_benchmark():
    missing = [t for t in BENCHMARK if not benchmark_present(t)]
    if not missing:
        print("benchmark datasets already in", DATA_DIR)
        return
    try:
        import gdown
    except ImportError:
        sys.exit("pip install gdown, or download %s by hand into %s" % (DRIVE_FOLDER, DATA_DIR))
    tmp = tempfile.mkdtemp(prefix="parity-benchmark-")
    gdown.download_folder(DRIVE_FOLDER, output=tmp, quiet=False, remaining_ok=True)
    for topic in missing:
        found = [root for root, _dirs, files in os.walk(tmp)
                 if topic + "_red_pre_labeled_nodes.tsv" in files]
        if not found:
            print("not found in the download:", topic, "- download it by hand from", DRIVE_FOLDER)
            continue
        shutil.copytree(found[0], os.path.join(DATA_DIR, topic))
        print("wrote", os.path.join(DATA_DIR, topic))
    shutil.rmtree(tmp)
    still = [t for t in BENCHMARK if not benchmark_present(t)]
    if still:
        sys.exit("missing benchmark datasets: " + ", ".join(still))


def download_large(name):
    out = os.path.join(DATA_DIR, "large", LARGE[name])
    if os.path.exists(out):
        print(name, "already in", out)
        return
    os.makedirs(os.path.dirname(out), exist_ok=True)
    print("downloading", URLS[name])
    with urllib.request.urlopen(URLS[name]) as r:
        payload = r.read()
    if URLS[name].endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(payload)) as z:
            text = z.read(LARGE[name]).decode()
        # MatrixMarket: drop the comment lines and the size line; one edge "u v" per line remains
        lines = [l for l in text.splitlines(keepends=True) if not l.startswith("%")][1:]
        text = "".join(lines)
    else:
        text = gzip.decompress(payload).decode()
    with open(out, "w") as f:
        f.write(text)
    print("wrote", out)


def main(args):
    targets = args or ["benchmark", "large"]
    for t in targets:
        if t == "benchmark":
            download_benchmark()
        elif t == "large":
            for name in URLS:
                download_large(name)
        elif t in ALIASES:
            download_large(ALIASES[t])
        else:
            sys.exit("unknown dataset %s (benchmark, large, s-br, twitter, gplus)" % t)


if __name__ == "__main__":
    main(sys.argv[1:])
