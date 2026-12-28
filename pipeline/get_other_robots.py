"""Downloads the recordings that other_robots.py needs (about 1.3 GB, about an hour).   python get_other_robots.py

Both data sets are on Zenodo. Only the needed files are taken out of the two zip archives, at a pace the site allows.
Files that are already there are skipped, so it can be stopped and started again.
"""
import hashlib
import http.client
import io
import re
import time
import urllib.request
import zipfile
from data import HERE

ZENODO = "https://zenodo.org/api/records/{}/content"
UR5, MITSUBISHI = ZENODO.format("24983460/files/UR5_CrossTask_v1.zip"), ZENODO.format("20817531/files/ME-AD.zip")
OPERATIONS = ["1050", "1051", "1052", "1053", "1100", "1101", "1102", "1103", "3000", "3100"]
PAUSE = 0.75                                             # seconds between requests


class RemoteFile(io.RawIOBase):
    """Reads parts of a file on the web, so that zipfile can open it without downloading all of it."""
    def __init__(self, url):
        self.url, self.at = url, 0
        self.size = int(self.ask(0, 0)[1].split("/")[1])

    def ask(self, first, last):
        for attempt in range(6):
            time.sleep(PAUSE)
            try:
                with urllib.request.urlopen(urllib.request.Request(self.url, headers={"Range": f"bytes={first}-{last}"}), timeout=120) as r:
                    data, where = r.read(), r.headers["Content-Range"]
                if len(data) == last - first + 1: return data, where
            except (OSError, http.client.HTTPException) as problem:
                if attempt == 5: raise
                time.sleep(61 if getattr(problem, "code", 0) == 429 else 5)      # 429 means "slow down": wait a minute
        raise OSError("The download keeps breaking off; please try again later")

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.at

    def seek(self, offset, whence=0):
        self.at = offset + (0, self.at, self.size)[whence]; return self.at

    def readinto(self, buffer):
        if self.at >= self.size: return 0
        data = self.ask(self.at, min(self.size, self.at + len(buffer)) - 1)[0]
        buffer[:len(data)] = data; self.at += len(data); return len(data)


def save(archive, item, target, sha256=None):
    if target.exists(): return
    data = archive.read(item)                            # zipfile checks for transfer errors itself
    assert sha256 is None or hashlib.sha256(data).hexdigest() == sha256, f"{target.name} is damaged"
    part = target.with_suffix(".part"); part.write_bytes(data); part.rename(target); print(target.name, flush=True)


def ur5(folder):
    archive = zipfile.ZipFile(io.BufferedReader(RemoteFile(UR5), 8 << 20))
    sums = {line.split()[1].lstrip("*").split("/")[-1]: line.split()[0] for line in archive.read("SHA256SUMS.txt").decode().splitlines() if line.strip()}
    save(archive, "cycles.csv", folder / "cycles.csv")
    for item in archive.namelist():
        name = item.split("/")[-1]
        if name.endswith(".h5") and "_A5_" not in name: save(archive, item, folder / name, sums[name])


def mitsubishi(folder):
    archive = zipfile.ZipFile(io.BufferedReader(RemoteFile(MITSUBISHI), 1 << 18)); found = {k: [] for k in OPERATIONS}
    for item in archive.namelist():
        m = re.fullmatch(r"ME-AD/CSV/(\d{4})_CSV/Remove_grease_Data\((\d+)-\d+\)\.csv", item)
        if m and m[1] in found: found[m[1]].append((int(m[2]), item))
    for operation, items in found.items():
        for number, (first, item) in enumerate(sorted(items)):
            if number < 70 or number >= len(items) - 50: save(archive, item, folder / f"{operation}_{number:05d}_{first:06d}.csv")


if __name__ == "__main__":
    for name, get in (("ur5", ur5), ("mitsubishi", mitsubishi)):
        folder = HERE / "other_robots" / name; folder.mkdir(parents=True, exist_ok=True); get(folder)
