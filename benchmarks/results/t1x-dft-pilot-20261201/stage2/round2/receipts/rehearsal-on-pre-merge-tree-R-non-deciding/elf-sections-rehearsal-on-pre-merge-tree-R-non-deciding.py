"""Read only compiler outputs from the rehearsal on pre-merge tree R; non-deciding."""
from hashlib import file_digest, sha256
import json
import mmap
from pathlib import Path
import struct
import sys

root = Path(sys.argv[1])
build = root / 'active/build'
lib = build / 'libgenerativeqc.so.0.1.0'
with lib.open('rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as elf:
    ident, _, _, _, _, _, offset, _, _, _, _, size, sections, str_index = struct.unpack_from('<16sHHIQQQIHHHHHH', elf)
    assert ident.startswith(b'\x7fELF\x02\x01')
    table = [struct.unpack_from('<IIQQQQIIQQ', elf, offset + size * i) for i in range(sections)]
    string_start = table[str_index][4]
    result = {}
    for row in table:
        label, section_type, _, _, start, length, *_ = row
        name = elf[string_start + label:elf.find(b'\x00', string_start + label)].decode()
        if section_type == 8:
            result[name] = dict(size=length, sha=None)
        else:
            result[name] = dict(size=length, sha=sha256(elf[start:start + length]).hexdigest())

def digest(file):
    with file.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()

compiled = {}
for file in sorted(build.rglob('*')):
    if file.suffix in ('.o', '.a', '.cubin', '.ptx') and file.is_file():
        compiled[str(file.relative_to(build))] = [file.stat().st_size, digest(file)]
print(json.dumps(dict(label='rehearsal on pre-merge tree R; non-deciding', sections=result, compiled=compiled,
                      commands_sha256=digest(root / 'active/build-receipts/compiler-commands.txt')), indent=2))
