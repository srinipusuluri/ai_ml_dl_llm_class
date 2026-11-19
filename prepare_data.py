"""Download EMNIST handwritten letters (once) and cache a small subset.

EMNIST (NIST) is a large public set of real handwritten characters.
We only keep the 'letters' split and N samples per letter so training in
pure NumPy stays fast.  Output: data/letters.npz
"""
import gzip, io, os, sys, urllib.request, zipfile
import numpy as np

URL = "https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip"
HERE = os.path.dirname(os.path.abspath(__file__))
ZIP = os.path.join(HERE, "data", "emnist.zip")
OUT = os.path.join(HERE, "data", "letters.npz")
PER_CLASS = 800          # samples kept per letter (train+test)


def idx_images(raw):
    n, r, c = np.frombuffer(raw[4:16], dtype=">u4")
    return np.frombuffer(raw[16:], dtype=np.uint8).reshape(n, r, c)


def idx_labels(raw):
    return np.frombuffer(raw[8:], dtype=np.uint8)


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    if os.path.exists(OUT):
        print("already prepared:", OUT); return
    if not os.path.exists(ZIP):
        print("Downloading EMNIST (~560 MB, one time only)...")
        req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req) as resp, open(ZIP + ".part", "wb") as f:
            total, done = int(resp.headers.get("Content-Length", 0)), 0
            while chunk := resp.read(1 << 20):
                f.write(chunk); done += len(chunk)
                sys.stdout.write(f"\r  {done/1e6:6.0f} / {total/1e6:.0f} MB"); sys.stdout.flush()
        os.replace(ZIP + ".part", ZIP); print()
    with zipfile.ZipFile(ZIP) as z:
        names = {os.path.basename(n): n for n in z.namelist()}
        imgs = idx_images(gzip.decompress(z.read(names["emnist-letters-train-images-idx3-ubyte.gz"])))
        labs = idx_labels(gzip.decompress(z.read(names["emnist-letters-train-labels-idx1-ubyte.gz"])))
    # EMNIST images are stored transposed -> fix orientation. labels are 1..26 -> 0..25
    imgs = imgs.transpose(0, 2, 1)
    labs = labs.astype(np.int64) - 1
    rng = np.random.default_rng(0)
    keep = np.concatenate([rng.permutation(np.where(labs == k)[0])[:PER_CLASS] for k in range(26)])
    keep = rng.permutation(keep)
    np.savez_compressed(OUT, x=imgs[keep], y=labs[keep])
    print("saved", OUT, imgs[keep].shape)
    os.remove(ZIP)  # free the 560 MB


if __name__ == "__main__":
    main()
