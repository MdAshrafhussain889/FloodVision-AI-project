"""
Unified downloader for all flood datasets.
Correct URLs found Jul 2026.
"""
import subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"

DATASET_URLS = {
    "medic": {
        "url": "https://crisisnlp.qcri.org/data/medic/MEDIC.tar.gz",
        "dir": "medic",
        "size_gb": 11.0,
        "note": "Extracts to MEDIC/ — then reorganize into flood/nonflood"
    },
    "worldfloods": {
        "url": "https://huggingface.co/datasets/isp-uv-es/WorldFloodsv2",
        "dir": "worldfloods",
        "size_gb": 76.0,
        "note": "Use: huggingface-cli download --repo-type dataset isp-uv-es/WorldFloodsv2"
    },
    "sen1floods11": {
        "url": "gs://sen1floods11/",
        "dir": "sen1floods11",
        "size_gb": 14.0,
        "note": "Use: gsutil -m rsync -r gs://sen1floods11/ data/raw/sen1floods11/"
    },
    "floodnet": {
        "url": "https://www.dropbox.com/scl/fo/k33qdif15ns2qv2jdxvhx/ANGaa8iPRhvlrvcKXjnmNRc?rlkey=ao2493wzl1cltonowjdbrnp7f&e=2&dl=1",
        "dir": "floodnet",
        "size_gb": 3.0,
        "note": "Dropbox download — may need multiple attempts"
    },
    "aifloodsense": {
        "url": "https://drive.google.com/file/d/1dYl8aeSi_HbRFDbELEM8FWyg6zOdqLRp",
        "dir": "aifloodsense",
        "size_gb": 0.055,
        "note": "Google Drive — use gdown"
    },
    "deepflood": {
        "url": "https://figshare.com/ndownloader/articles/28328339/versions/1",
        "dir": "deepflood",
        "size_gb": 4.5,
        "note": "Figshare — direct wget download"
    },
}

def download_with_wget(name, url, dest_dir, expected_mb, timeout=600):
    dest_dir.mkdir(parents=True, exist_ok=True)
    fname = url.split("/")[-1] if "." in url.split("/")[-1] else f"{name}.zip"
    fpath = dest_dir / fname
    if fpath.exists() and fpath.stat().st_size > expected_mb * 1e6 * 0.9:
        print(f"  {name}: already downloaded ({fpath.stat().st_size / 1e6:.0f} MB)")
        return True
    print(f"  {name}: downloading ({expected_mb:.0f} MB)...")
    result = subprocess.run(
        ["wget", "-q", "--show-progress", "-O", str(fpath), url],
        timeout=timeout
    )
    if result.returncode == 0 and fpath.exists():
        size = fpath.stat().st_size / 1e6
        print(f"  {name}: {size:.0f} MB downloaded")
        return True
    else:
        print(f"  {name}: download failed (return code {result.returncode})")
        return False

def main():
    args = sys.argv[1:]
    if args:
        datasets_to_download = [a for a in args if a in DATASET_URLS]
    else:
        datasets_to_download = list(DATASET_URLS.keys())

    print(f"Downloading: {', '.join(datasets_to_download)}")

    for name in datasets_to_download:
        info = DATASET_URLS[name]
        dest = RAW / info["dir"]
        expected_mb = info["size_gb"] * 1000

        print(f"\n{'='*50}")
        print(f"Dataset: {name}")
        print(f"{'='*50}")

        if name == "sen1floods11":
            print("  Use gsutil: gsutil -m rsync -r gs://sen1floods11/ data/raw/sen1floods11/")
        elif name == "worldfloods":
            print("  Use huggingface-cli download --repo-type dataset isp-uv-es/WorldFloodsv2")
            print("  Or download masks-only (~1.6 GB) from https://zenodo.org/records/8153514")
        elif name == "aifloodsense":
            subprocess.run(["gdown", info["url"].split("/file/d/")[1].split("/")[0], "-O", str(dest / "aifloodsense.zip"), "--fuzzy"], timeout=120)
        elif name == "floodnet":
            download_with_wget(name, info["url"], dest, expected_mb, timeout=1800)
        else:
            download_with_wget(name, info["url"], dest, expected_mb)

    print("\nDone. Run preprocessing scripts next.")

if __name__ == "__main__":
    main()
