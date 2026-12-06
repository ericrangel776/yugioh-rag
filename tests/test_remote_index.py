import hashlib
import io
import tarfile
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest

from yugioh_rag.remote_index import IndexDownloadError, ensure_index

URL = "https://api.github.test/repos/o/r/releases/assets/1"
TOKEN = "ghp-very-secret-token"


def make_archive(members: dict[str, bytes], *, symlink: tuple[str, str] | None = None) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        if symlink:
            info = tarfile.TarInfo(symlink[0])
            info.type = tarfile.SYMTYPE
            info.linkname = symlink[1]
            tar.addfile(info)
    return buffer.getvalue()


GOOD = make_archive({"index/chroma.sqlite3": b"db", "index/seg/data.bin": b"vectors"})


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def client_for(handler: Callable[[httpx.Request], httpx.Response]) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def serve(body: bytes, status: int = 200) -> tuple[httpx.Client, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(status, content=body)

    return client_for(handler), seen


def test_existing_index_is_used_without_download(tmp_path: Path) -> None:
    index = tmp_path / "index"
    index.mkdir()
    (index / "chroma.sqlite3").write_bytes(b"local")
    client, seen = serve(GOOD)
    assert ensure_index(index, URL, TOKEN, sha(GOOD), client=client) is False
    assert seen == []
    assert (index / "chroma.sqlite3").read_bytes() == b"local"


def test_downloads_verifies_and_unpacks(tmp_path: Path) -> None:
    index = tmp_path / "data" / "index"
    client, seen = serve(GOOD)
    assert ensure_index(index, URL, TOKEN, sha(GOOD).upper(), client=client) is True
    assert (index / "chroma.sqlite3").read_bytes() == b"db"
    assert (index / "seg" / "data.bin").read_bytes() == b"vectors"
    assert seen[0].headers["Authorization"] == f"Bearer {TOKEN}"
    assert seen[0].headers["Accept"] == "application/octet-stream"
    leftovers = [p.name for p in index.parent.iterdir() if p.name.startswith(".index-download-")]
    assert leftovers == []


def test_no_authorization_header_without_token(tmp_path: Path) -> None:
    client, seen = serve(GOOD)
    ensure_index(tmp_path / "index", URL, "", sha(GOOD), client=client)
    assert "Authorization" not in seen[0].headers


def test_redirect_is_followed_without_leaking_token(tmp_path: Path) -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.host == "api.github.test":
            return httpx.Response(
                302, headers={"Location": "https://objects.storage.test/blob?sig=1"}
            )
        return httpx.Response(200, content=GOOD)

    assert ensure_index(tmp_path / "index", URL, TOKEN, sha(GOOD), client=client_for(handler))
    assert [r.url.host for r in seen] == ["api.github.test", "objects.storage.test"]
    assert "Authorization" not in seen[1].headers


def test_checksum_mismatch_raises_and_leaves_nothing(tmp_path: Path) -> None:
    index = tmp_path / "index"
    client, _ = serve(GOOD)
    with pytest.raises(IndexDownloadError, match="SHA-256 does not match"):
        ensure_index(index, URL, TOKEN, sha(b"something else"), client=client)
    assert not index.exists()
    assert list(tmp_path.iterdir()) == []


def test_http_error_status_raises_without_token(tmp_path: Path) -> None:
    client, _ = serve(b"nope", status=404)
    with pytest.raises(IndexDownloadError, match="HTTP 404") as info:
        ensure_index(tmp_path / "index", URL, TOKEN, sha(GOOD), client=client)
    assert TOKEN not in str(info.value)


def test_network_error_raises_without_token(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"cannot connect, auth was {request.headers['Authorization']}")

    with pytest.raises(IndexDownloadError) as info:
        ensure_index(tmp_path / "index", URL, TOKEN, sha(GOOD), client=client_for(handler))
    assert TOKEN not in str(info.value)
    assert info.value.__cause__ is None  # the original message (with the token) is not chained


def test_path_traversal_member_is_rejected(tmp_path: Path) -> None:
    evil = make_archive({"index/chroma.sqlite3": b"db", "../escaped.txt": b"x"})
    client, _ = serve(evil)
    with pytest.raises(IndexDownloadError, match="could not be unpacked"):
        ensure_index(tmp_path / "data" / "index", URL, TOKEN, sha(evil), client=client)
    assert not (tmp_path / "data" / "escaped.txt").exists()
    assert not (tmp_path / "escaped.txt").exists()


def test_symlink_out_of_destination_is_rejected(tmp_path: Path) -> None:
    evil = make_archive({"index/chroma.sqlite3": b"db"}, symlink=("index/link", "/etc/passwd"))
    client, _ = serve(evil)
    with pytest.raises(IndexDownloadError, match="could not be unpacked"):
        ensure_index(tmp_path / "index", URL, TOKEN, sha(evil), client=client)


def test_archive_without_index_marker_raises(tmp_path: Path) -> None:
    wrong = make_archive({"other/file.txt": b"x"})
    client, _ = serve(wrong)
    with pytest.raises(IndexDownloadError, match="no index/chroma.sqlite3"):
        ensure_index(tmp_path / "index", URL, TOKEN, sha(wrong), client=client)


def test_no_url_and_no_index_raises(tmp_path: Path) -> None:
    client, _ = serve(GOOD)
    with pytest.raises(IndexDownloadError, match="no index URL"):
        ensure_index(tmp_path / "index", "", TOKEN, sha(GOOD), client=client)


def test_url_without_checksum_raises(tmp_path: Path) -> None:
    client, seen = serve(GOOD)
    with pytest.raises(IndexDownloadError, match="SHA-256"):
        ensure_index(tmp_path / "index", URL, TOKEN, "", client=client)
    assert seen == []


def test_incomplete_existing_dir_is_not_deleted(tmp_path: Path) -> None:
    index = tmp_path / "index"
    index.mkdir()
    (index / "half.bin").write_bytes(b"partial")
    client, seen = serve(GOOD)
    with pytest.raises(IndexDownloadError, match="not a complete index"):
        ensure_index(index, URL, TOKEN, sha(GOOD), client=client)
    assert (index / "half.bin").exists()
    assert seen == []


def test_empty_existing_dir_is_filled(tmp_path: Path) -> None:
    index = tmp_path / "index"
    index.mkdir()
    client, _ = serve(GOOD)
    assert ensure_index(index, URL, TOKEN, sha(GOOD), client=client) is True
    assert (index / "chroma.sqlite3").exists()
