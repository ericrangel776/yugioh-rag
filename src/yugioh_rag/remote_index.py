"""Download the prebuilt search index for the hosted web demo.

The archive is a `.tar.gz` whose top-level folder is `index/` (built with
`tar czf index.tar.gz -C data index`). It is fetched from a private URL with a bearer token,
checked against a SHA-256, and unpacked with tarfile's "data" filter, which rejects absolute
paths, `..` and links. Local development never downloads: an existing index is used as is.
"""

import hashlib
import logging
import shutil
import tarfile
import tempfile
from pathlib import Path

import httpx

logger = logging.getLogger(__name__)

INDEX_MARKER = "chroma.sqlite3"  # present in every built index
ARCHIVE_ROOT = "index"
CHUNK_BYTES = 1 << 20
TIMEOUT = httpx.Timeout(30.0, read=120.0)


class IndexDownloadError(Exception):
    """The index could not be downloaded, verified or unpacked. Never contains the token."""


def has_index(index_dir: Path) -> bool:
    return (index_dir / INDEX_MARKER).is_file()


def _download(client: httpx.Client, url: str, token: str, dest: Path) -> str:
    """Stream `url` into `dest`; return the SHA-256 (hex) of what was written."""
    headers = {"Accept": "application/octet-stream"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    digest = hashlib.sha256()
    try:
        # httpx drops Authorization when a redirect leaves the origin (GitHub's signed URL).
        with client.stream("GET", url, headers=headers, follow_redirects=True) as response:
            if response.status_code != 200:
                raise IndexDownloadError(f"index download failed: HTTP {response.status_code}")
            with dest.open("wb") as out:
                for block in response.iter_bytes(CHUNK_BYTES):
                    digest.update(block)
                    out.write(block)
    except httpx.HTTPError as exc:
        raise IndexDownloadError(f"index download failed: {type(exc).__name__}") from None
    return digest.hexdigest()


def ensure_index(
    index_dir: Path, url: str, token: str, sha256: str, *, client: httpx.Client
) -> bool:
    """Make sure `index_dir` holds an index. Returns True if it was downloaded now.

    Raises IndexDownloadError when there is no index and none can be fetched, the checksum
    does not match, the archive is unsafe or malformed, or `index_dir` exists but is not a
    complete index (it is never deleted here).
    """
    if has_index(index_dir):
        return False
    if not url:
        raise IndexDownloadError(f"no index at {index_dir} and no index URL configured")
    if not sha256:
        raise IndexDownloadError("an index URL needs its SHA-256 (YUGIOH_RAG_INDEX_SHA256)")
    if index_dir.exists() and any(index_dir.iterdir()):
        raise IndexDownloadError(f"{index_dir} exists but is not a complete index; remove it")

    index_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=index_dir.parent, prefix=".index-download-") as tmp:
        work = Path(tmp)
        archive = work / "index.tar.gz"
        logger.info("downloading the search index")
        actual = _download(client, url, token, archive)
        if actual != sha256.lower():
            raise IndexDownloadError("index archive SHA-256 does not match; refusing to use it")
        unpacked = work / "unpacked"
        try:
            with tarfile.open(archive, "r:gz") as tar:
                tar.extractall(unpacked, filter="data")
        except (tarfile.TarError, OSError) as exc:
            raise IndexDownloadError(f"index archive could not be unpacked: {exc}") from None
        root = unpacked / ARCHIVE_ROOT
        if not has_index(root):
            raise IndexDownloadError(f"index archive has no {ARCHIVE_ROOT}/{INDEX_MARKER}")
        if index_dir.exists():
            index_dir.rmdir()  # empty, checked above
        shutil.move(str(root), str(index_dir))
    logger.info("search index ready at %s", index_dir)
    return True
