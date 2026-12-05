"""Read the exact native library named by a frozen campaign config."""
import ctypes
import hashlib
import json
import os
import sys
from pathlib import Path

config, expected = sys.argv[1:]
docs = json.loads(Path(config).read_text())
assert docs["source_revision"] == expected, docs["source_revision"]
path = Path(os.environ["GENERATIVEQC_LIBRARY"]).resolve()
assert path == Path(docs["library_file"]).resolve(), path
with path.open("rb") as source:
    library_sha = hashlib.file_digest(source, "sha256").hexdigest()
assert library_sha == docs["library_sha256"], library_sha
library = ctypes.CDLL(str(path))
library.generativeqc_get_source_identity.restype = ctypes.c_char_p
actual = library.generativeqc_get_source_identity().decode()
assert actual == docs["native_source_identity"], actual
print(json.dumps(dict(revision=expected, library=str(path), sha256=library_sha, native_identity=actual)))
