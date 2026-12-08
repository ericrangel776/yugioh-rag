"""The frozen eval files never change without a deliberate, reviewed update of this test.

CLAUDE.md marks these files frozen, and the protect_files hook blocks editor tools from writing
them. This test also catches edits made any other way (a shell command, another tool, a merge).
If the user approves a change (as with the one recorded red-team item-bug fix), update the hash
here in the same commit and say why in the commit message.
"""

import hashlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

# SHA-256 of each file with CRLF normalized to LF (Windows checkouts use CRLF).
FROZEN = {
    "eval/hard.jsonl": "b1ceb315960324635a93af0c8948b09ffce7ee25fa74e446c6c85157d022e349",
    "eval/lockbox.jsonl": "5338945ad7e1b72737d4e2f2db0ab9de7352d3b4579d62fa805a5e59f38cd09b",
    "eval/lockbox-2.jsonl": "52e9574b7f4b33aaef606fc1d5e4c35cac9b6ed7c063f27276266a818fdc3c18",
    "eval/lockbox-3.jsonl": "c5427f0160034759811ee9da8bc7b8ace822261d47ab99a4bc312201f149fdb6",
    "eval/lockbox_2_sealed.txt": "ae916b6103abb60ff3321965ac3db2a2465d75627b03557eb448659be862a61b",
    "eval/lockbox_3_sealed.txt": "2dbf4ed0bc5c0caf88ef31927c67804aced2b5dd62c5cb159e0e28ca01569e2b",
    "eval/redteam.jsonl": "9f9ed131d7984554303cfb2f7caad8d908d51c72a171bf3746476cb9190ce780",
    "eval/followups.jsonl": "2808fd4199c51009d7257babacdb4aeddc244f88aac23dfca66d3371795631b9",
}


@pytest.mark.parametrize("path", sorted(FROZEN))
def test_frozen_eval_file_is_unchanged(path: str) -> None:
    data = (ROOT / path).read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(data).hexdigest() == FROZEN[path], (
        f"{path} is frozen (CLAUDE.md). Revert the change, or get the user's approval and "
        "update its hash in tests/test_frozen_eval.py in the same commit."
    )
