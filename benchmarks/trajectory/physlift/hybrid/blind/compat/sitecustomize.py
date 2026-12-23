"""Provide the standard file hashing call on the archived Python 3.10 runtime."""

import hashlib

if not hasattr(hashlib, "file_digest"):

    def file_digest(stream, name):
        h = hashlib.new(name)
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
        return h

    hashlib.file_digest = file_digest
