# -*- coding: utf-8 -*-
"""Fetch the two public datasets the case studies run on.

Neither dataset is redistributed here: both are third-party releases with
their own licences, and one is 176 MB.  This script downloads them from the
original sources into `data/` and verifies each file against the SHA-256
digests in `data/SHA256SUMS`, which are the digests of the exact files used
for the results in the paper.

    python scripts/download_data.py              # fetch what is missing
    python scripts/download_data.py --check      # verify only, no download
    python scripts/download_data.py --force      # re-fetch everything

Only the standard library is used, so the download works before the
scientific stack is installed.
"""

import _bootstrap  # noqa: F401  (puts the repository root on sys.path)

import argparse
import hashlib
import os
import sys
import urllib.request

from alrl import paths

HF = "https://huggingface.co/datasets/lmarena-ai/arena-human-preference-55k"
ADDM = "https://raw.githubusercontent.com/goptavares/aDDM-Toolbox/master"

# local name -> (url, approximate size in MB, what it is)
FILES = {
    "arena55k.csv": (
        HF + "/resolve/main/train.csv", 176,
        "Chatbot Arena human preference votes (case study 1)"),
    "addm_expdata.csv": (
        ADDM + "/addm_toolbox/data/expdata.csv", 1,
        "aDDM perceptual task trials (case study 2)"),
    "addm_fixations.csv": (
        ADDM + "/addm_toolbox/data/fixations.csv", 4,
        "aDDM perceptual task fixations (case study 2)"),
}


def read_expected():
    """Parse `data/SHA256SUMS` into {filename: digest}."""
    path = os.path.join(paths.DATA, "SHA256SUMS")
    expected = {}
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            digest, name = line.split()
            expected[name.lstrip("*")] = digest
    return expected


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def download(url, dest, size_mb):
    """Download to a temporary file, then move it into place."""
    tmp = dest + ".part"
    print("  downloading (~%d MB) %s" % (size_mb, url))
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as out:
        total = 0
        while True:
            block = r.read(1 << 20)
            if not block:
                break
            out.write(block)
            total += len(block)
            if size_mb >= 20:
                print("\r    %6.1f MB" % (total / 1e6), end="", flush=True)
        if size_mb >= 20:
            print()
    os.replace(tmp, dest)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true",
                    help="verify existing files without downloading")
    ap.add_argument("--force", action="store_true",
                    help="re-download even if the file is present")
    args = ap.parse_args()

    os.makedirs(paths.DATA, exist_ok=True)
    expected = read_expected()
    failures = []

    for name, (url, size_mb, what) in FILES.items():
        dest = os.path.join(paths.DATA, name)
        print("%s -- %s" % (name, what))
        if args.force or not os.path.exists(dest):
            if args.check:
                print("  MISSING")
                failures.append(name)
                continue
            download(url, dest, size_mb)
        digest = sha256(dest)
        if digest == expected.get(name):
            print("  ok, sha256 %s" % digest[:16])
        else:
            print("  CHECKSUM MISMATCH\n    expected %s\n    got      %s"
                  % (expected.get(name), digest))
            failures.append(name)

    if failures:
        print("\nFailed: %s" % ", ".join(failures))
        if args.check:
            print("Run without --check to download.")
        else:
            print("A checksum mismatch means the upstream file changed since "
                  "publication; the results in results/ were produced with "
                  "the digests listed in data/SHA256SUMS.")
        return 1
    print("\nAll datasets present and verified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
