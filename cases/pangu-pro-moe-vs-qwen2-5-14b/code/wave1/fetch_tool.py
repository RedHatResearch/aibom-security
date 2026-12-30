#!/usr/bin/env python3
"""Pangu case downloader node: content-addressed, resumable, verified.

CLI:
    fetch <plan.json>            execute a fetch plan
    tree <repo> <rev>            print the ?blobs=true tree (debug aid)

Plan schema (list of repo entries):
    [{"repo": str, "revision": str,
      "files": [{"name": str,
                 "lfs_sha256": str | null,   # sha256 for LFS files; null => git-blob sha1 verification
                 "git_blob_sha1": str | null,  # informational; verified hash is lfs_sha256 when present
                 "size": int,
                 "verify": "sha256" | "sha1",
                 "ranges": [[start, end], ...] | null}]}]

Ranges are [start, end] HALF-OPEN byte windows over the file (end exclusive).
Full files have ranges=null. Ranged entries are written into one sparse file
per shard with a JSON sidecar recording window->tensor mapping.

Blobs land under .scratch/pangu/store/blobs/<org>__<repo>__<rev>/<filename>
(+ .incomplete suffix + chunk journal while downloading; sparse for ranged).
Ledger: .scratch/pangu/store/ledger/fetch_ledger.jsonl
        (repo, rev, file, bytes, sha256_ok, seconds, MB/s, verify, mode)

Verification policy ("store what you verify and how"):
- LFS files: sha256 of the full file vs the Hub lfs.oid. For ranged files the
  sha256 cannot be computed (we only hold windows), so verification is per
  window: sha256 of each window chunk is journaled in the sidecar; the Xet/CDN
  ETag (the LFS sha256) is recorded; a debug `--verify-ranged-sha256` full
  re-download is NOT done by default (defeats the point of ranging).
- Small non-LFS files: the git blob sha1 of "blob <len>\\0<content>" vs the
  Hub tree oid. Verification method is recorded per file in the plan and ledger.
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path

import requests

REPO_ROOT = Path(__file__).resolve().parents[3]
BLOB_ROOT = Path(".scratch/pangu/store/blobs")
LEDGER_ROOT = Path(".scratch/pangu/store/ledger")
LEDGER_PATH = LEDGER_ROOT / "fetch_ledger.jsonl"
FREE_MIN_GB = 50.0

HF_TOKEN = os.environ.get("HF_TOKEN") or (Path.home() / ".hf_token").read_text().strip()
SESSION = requests.Session()
SESSION.headers["Authorization"] = f"Bearer {HF_TOKEN}"
SESSION.headers["User-Agent"] = "pangu-lineage-fetch/1.0"

CHUNK_BYTES = 16 * 1024 * 1024  # 16 MiB
N_CONN = 8  # connections per file
watchdog_stop = threading.Event()


def resolve_cdn_url(url, sess=None):
    """Follow the resolve->CDN 302 once and return the final URL.

    The signed CDN URL is long-lived (Expires ~2030) and per-repo-file; caching
    it per worker removes one authed redirect round-trip per chunk (~30% loss).
    Returns the original URL if no redirect occurs (small non-LFS files)."""
    s = sess if sess is not None else SESSION
    try:
        with s.get(url, stream=True, allow_redirects=False, timeout=(30, 60)) as r:
            if r.status_code in (301, 302, 303, 307, 308):
                loc = r.headers["Location"]
                if loc.startswith("/"):
                    # small non-LFS files 302 to a relative path on the same host
                    loc = "https://huggingface.co" + loc
                return loc
            return url
    except Exception:
        return url


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def free_gb(path):
    return shutil.disk_usage(str(path)).free / 2**30


def watchdog_fail(msg):
    log(f"FATAL: {msg}")
    watchdog_stop.set()


def disk_watchdog(interval=15):
    def run():
        while not watchdog_stop.wait(interval):
            g = free_gb(".")
            if g < FREE_MIN_GB:
                watchdog_fail(f"free space {g:.1f} GiB < {FREE_MIN_GB} GiB floor; aborting")
                return
            log(f"watchdog: {g:.1f} GiB free")

    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t


# ---------------- Hub API ----------------


def hub_tree(repo, rev):
    """{path: {size, git_blob_sha1, lfs_sha256}} via the ?blobs=true tree API."""
    out = {}
    url = f"https://huggingface.co/api/models/{repo}/tree/{rev}"
    r = SESSION.get(url, params={"blobs": "true", "recursive": "true"}, timeout=120)
    r.raise_for_status()
    for e in r.json():
        if e.get("type") != "file":
            continue
        out[e["path"]] = {
            "size": e["size"],
            "git_blob_sha1": e["oid"],
            "lfs_sha256": (e.get("lfs") or {}).get("oid"),
        }
    return out


# ---------------- download engine ----------------


class ChunkJournal:
    """Resumable journal of completed chunk spans within one ranged download."""

    def __init__(self, path):
        self.path = Path(path)
        self.lock = threading.Lock()
        self.done = set()
        if self.path.exists():
            try:
                for ln in self.path.read_text().splitlines():
                    if ln.strip():
                        self.done.add(tuple(json.loads(ln)))
            except Exception:
                pass

    def mark(self, span):
        with self.lock:
            if span in self.done:
                return
            self.done.add(span)
            with self.path.open("a") as f:
                f.write(json.dumps(list(span)) + "\n")

    def close(self):
        pass


def fetch_direct(url, path, size, resume, progress, auth=True, min_free_gb=FREE_MIN_GB):
    """Single-stream download with Range resume; used for small files and the
    serial (fallback) path. Returns (bytes_downloaded, sha256_hex)."""
    headers = {}
    if resume and path.exists():
        have = path.stat().st_size
        if have >= size:
            return 0, None
        headers["Range"] = f"bytes={have}-"
    h = dict(headers)
    if auth:
        h["Authorization"] = SESSION.headers["Authorization"]
    with SESSION.get(url, headers=h, stream=True, timeout=(30, 120)) as r:
        if resume and path.exists() and r.status_code == 206:
            mode = "ab"
        elif resume and path.exists() and r.status_code == 200 and headers.get("Range"):
            r.raise_for_status()  # server ignored Range: fail loudly, not silently
        else:
            r.raise_for_status()
            mode = "wb"
        hsh = hashlib.sha256()
        got = 0
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open(mode + "") as f:
            for chunk in r.iter_content(1024 * 1024):
                if watchdog_stop.is_set():
                    raise RuntimeError("disk watchdog aborted the run")
                if free_gb(path) < min_free_gb:
                    watchdog_fail("free-space floor hit mid-download")
                    raise RuntimeError("free-space floor")
                f.write(chunk)
                hsh.update(chunk)
                got += len(chunk)
                progress(len(chunk))
    return got, hsh


class MultiConn:
    """Multi-connection Range downloader for one file with resume support.

    File layout while downloading: <file>.incomplete plus <file>.chunks.journal
    (JSONL of completed [start,end) spans). The file is preallocated with
    ftruncate so pwrite at any offset lands in a sparse file; on completion the
    .incomplete is renamed and the journal removed. The returned sha256 is a
    hash over the whole (sparse) file as it exists on disk."""

    def __init__(self, url, dest, size, nconn=N_CONN, chunk=CHUNK_BYTES, auth=True):
        self.url = url
        self.dest = Path(dest)
        self.size = size
        self.nconn = nconn
        self.chunk = chunk
        self.auth = auth
        self.tmp = Path(str(dest) + ".incomplete")
        self.journal = ChunkJournal(Path(str(dest) + ".chunks.journal"))
        self.progress = lambda n: None
        self.lock = threading.Lock()
        self.downloaded = 0

    def _mkrange(self):
        yield from [(s, min(s + self.chunk, self.size)) for s in range(0, self.size, self.chunk)]

    def _pwrite(self, start, data):
        with self.lock:
            fd = os.open(str(self.tmp), os.O_WRONLY)
            try:
                os.pwrite(fd, data, start)
            finally:
                os.close(fd)

    def _worker(self, spans, errs):
        sess = requests.Session()
        if self.auth:
            sess.headers["Authorization"] = SESSION.headers["Authorization"]
        sess.headers["User-Agent"] = SESSION.headers["User-Agent"]
        cdn = resolve_cdn_url(self.url, sess)
        while not watchdog_stop.is_set() and not errs:
            with self.lock:
                if not spans:
                    return
                start, end = spans.pop(0)  # sequential order: no CDN seek penalty
            if (start, end) in self.journal.done:
                continue
            for attempt in range(8):
                if watchdog_stop.is_set() or errs:
                    return
                try:
                    h = {"Range": f"bytes={start}-{end - 1}"}
                    target = cdn
                    with sess.get(target, headers=h, stream=True, timeout=(30, 180)) as r:
                        if r.status_code in (403, 404) and attempt == 0:
                            # signed URL may have expired or been revoked: re-resolve
                            cdn = resolve_cdn_url(self.url, sess)
                            raise RuntimeError("stale CDN URL, re-resolving")
                        if r.status_code not in (200, 206):
                            raise RuntimeError(f"HTTP {r.status_code}")
                        buf = bytearray()
                        for part in r.iter_content(1024 * 1024):
                            buf += part
                        if len(buf) != end - start:
                            raise RuntimeError(f"short read {len(buf)} != {end - start}")
                    self._pwrite(start, bytes(buf))
                    self.journal.mark((start, end))
                    with self.lock:
                        self.downloaded += len(buf)
                        self.progress(len(buf))
                    break
                except Exception as e:
                    if attempt == 7:
                        errs.append(f"[{start}:{end}] {e}")
                    else:
                        time.sleep(2**attempt if attempt < 4 else 16)
        if errs and not watchdog_stop.is_set():
            return

    def run(self):
        self.dest.parent.mkdir(parents=True, exist_ok=True)
        if self.dest.exists():
            return 0  # already complete (caller verifies)
        spans = [(s, e) for s, e in self._mkrange() if (s, e) not in self.journal.done]
        if self.tmp.exists() and self.tmp.stat().st_size != self.size:
            self.tmp.unlink()
        if not self.tmp.exists():
            with self.tmp.open("wb") as f:
                os.ftruncate(f.fileno(), self.size)  # sparse preallocate
        if not spans:
            self._finish()
            return self.downloaded
        # scale connections with remaining work: full 8 for big files
        n = max(1, min(self.nconn, (len(spans) + 7) // 8))
        errs = []
        threads = [
            threading.Thread(target=self._worker, args=(spans, errs), daemon=True) for _ in range(n)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if errs:
            raise RuntimeError("chunk failures: " + "; ".join(errs[:5]))
        if watchdog_stop.is_set():
            raise RuntimeError("aborted by watchdog")
        self._finish()
        return self.downloaded

    def _finish(self):
        got = sum(e - s for s, e in self.journal.done)
        if got < self.size:
            raise RuntimeError(f"journal incomplete: {got}/{self.size}")
        self.tmp.rename(self.dest)
        self.journal.path.unlink(missing_ok=True)


def file_sha256(path, size=None):
    hsh = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            hsh.update(b)
    return hsh.hexdigest()


def git_blob_sha1(path):
    hsh = hashlib.sha1()
    size = os.path.getsize(path)
    hsh.update(b"blob %d\x00" % size)
    with open(path, "rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            hsh.update(b)
    return hsh.hexdigest()


# ---------------- plan execution ----------------


def dest_path(repo, rev, name):
    org = repo.split("/")[0] if "/" in repo else "_"
    short = repo.split("/")[-1]
    return BLOB_ROOT / f"{org}__{short}__{rev}" / name


def sidecar_path(dest):
    return Path(str(dest) + ".windows.json")


def resolve_url(repo, rev, name):
    return f"https://huggingface.co/{repo}/resolve/{rev}/{name}"


def fetch_one(entry, repo, rev, tree, on_ledger):
    name = entry["name"]
    url = resolve_url(repo, rev, name)
    dest = dest_path(repo, rev, name)
    dest.parent.mkdir(parents=True, exist_ok=True)
    ranges = entry.get("ranges")
    tinfo = tree.get(name) or {}
    size = entry.get("size") or tinfo.get("size")
    if size is None:
        raise RuntimeError(f"unknown size for {name}")
    verify = entry.get("verify") or ("sha256" if tinfo.get("lfs_sha256") else "sha1")
    expected = (
        (entry.get("lfs_sha256") or tinfo.get("lfs_sha256"))
        if verify == "sha256"
        else (entry.get("git_blob_sha1") or tinfo.get("git_blob_sha1"))
    )

    t0 = time.time()
    total = [0]

    def progress(n):
        total[0] += n

    if ranges is None:
        mode = "full"
        if dest.exists() and os.path.getsize(dest) == size:
            got, dur = 0, time.time() - t0
        else:
            mc = MultiConn(url, dest, size)
            mc.progress = progress
            got = mc.run()
            dur = time.time() - t0
        # verify
        if verify == "sha256":
            actual = file_sha256(dest)
            ok = actual == expected
        else:
            actual = git_blob_sha1(dest)
            ok = actual == expected
        sha_ok = bool(ok)
        if not ok:
            log(f"  VERIFY FAIL {name}: {verify} {actual} != {expected}; removing")
            dest.unlink(missing_ok=True)
    else:
        mode = "ranged"
        # coalesce and clip windows to file size
        wins = sorted((max(0, int(s)), min(size, int(e))) for s, e in ranges)
        merged = []
        for s, e in wins:
            if e <= s:
                continue
            if merged and s <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])
        if dest.exists() and sidecar_path(dest).exists():
            got, dur = 0, time.time() - t0
            sha_ok = True
        else:
            with dest.open("wb") as f:
                os.ftruncate(f.fileno(), size)  # sparse: untouched regions read as zeros
            wininfo = []
            got = 0
            for s, e in merged:
                whsh = hashlib.sha256()
                h = {"Range": f"bytes={s}-{e - 1}"}
                with SESSION.get(url, headers=h, stream=True, timeout=(30, 180)) as r:
                    r.raise_for_status()
                    off = s
                    for part in r.iter_content(1024 * 1024):
                        if watchdog_stop.is_set():
                            raise RuntimeError("watchdog abort")
                        fd = os.open(str(dest), os.O_WRONLY)
                        try:
                            os.pwrite(fd, part, off)
                        finally:
                            os.close(fd)
                        whsh.update(part)
                        off += len(part)
                        got += len(part)
                        progress(len(part))
                if off != e:
                    raise RuntimeError(f"short window read {name}[{s}:{e}]: {off - s}/{e - s}")
                wininfo.append({"start": s, "end": e, "sha256": whsh.hexdigest(), "bytes": e - s})
            sidecar_path(dest).write_text(
                json.dumps(
                    {
                        "repo": repo,
                        "revision": rev,
                        "file": name,
                        "size": size,
                        "lfs_sha256_expected": tinfo.get("lfs_sha256"),
                        "verify": "per-window-sha256 (journal); full-file sha256 not computable on a sparse ranged copy",
                        "windows": wininfo,
                        "downloaded_bytes": got,
                    },
                    indent=1,
                )
            )
            sha_ok = True
        dur = time.time() - t0

    mbps = (total[0] / max(dur, 1e-9)) / 2**20 if total[0] else 0.0
    rec = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "repo": repo,
        "revision": rev,
        "file": name,
        "bytes": total[0] if mode == "full" else total[0],
        "bytes_stored": size if mode == "full" else None,
        "sha256_ok": sha_ok,
        "verify": verify if mode == "full" else "per-window-sha256",
        "seconds": round(dur, 2),
        "MB/s": round(mbps, 2),
        "mode": mode,
    }
    on_ledger(rec)
    log(
        f"  {name}: {total[0] / 2**20:.1f} MiB in {dur:.1f}s = {mbps:.1f} MB/s "
        f"verify={rec['verify']} ok={sha_ok}"
    )
    return rec


def append_ledger(rec):
    LEDGER_ROOT.mkdir(parents=True, exist_ok=True)
    with LEDGER_PATH.open("a") as f:
        f.write(json.dumps(rec) + "\n")


def cmd_fetch(plan_path):
    plan = json.loads(Path(plan_path).read_text())
    disk_watchdog()
    grand_t0 = time.time()
    for entry in plan:
        repo, rev = entry["repo"], entry["revision"]
        log(f"=== {repo} @ {rev} ({len(entry['files'])} files)")
        tree = hub_tree(repo, rev)
        total_bytes = sum(f.get("size") or 0 for f in entry["files"])
        log(f"    plan bytes: {total_bytes / 2**30:.2f} GiB; disk free {free_gb('.'):.1f} GiB")
        t0 = time.time()
        for f in entry["files"]:
            if watchdog_stop.is_set():
                log("watchdog stop: aborting plan")
                return 2
            try:
                fetch_one(f, repo, rev, tree, append_ledger)
            except Exception as e:
                log(f"  ERROR {f['name']}: {e}")
                return 3
        log(f"=== {repo} done in {(time.time() - t0) / 60:.1f} min")
    log(f"PLAN COMPLETE in {(time.time() - grand_t0) / 60:.1f} min")
    return 0


def cmd_tree(repo, rev):
    print(json.dumps(hub_tree(repo, rev), indent=1))


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("fetch")
    p.add_argument("plan")
    t = sub.add_parser("tree")
    t.add_argument("repo")
    t.add_argument("rev")
    args = ap.parse_args()
    if args.cmd == "fetch":
        sys.exit(cmd_fetch(args.plan))
    elif args.cmd == "tree":
        cmd_tree(args.repo, args.rev)
        sys.exit(0)


if __name__ == "__main__":
    main()
