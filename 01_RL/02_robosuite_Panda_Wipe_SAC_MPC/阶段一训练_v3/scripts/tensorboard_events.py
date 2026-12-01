"""Scalar-only TensorBoard Event/TFRecord writer without extra runtime dependencies.

Wire fields follow TensorBoard compat/proto/{event,summary}.proto. Framing uses
little-endian uint64 lengths and masked CRC32C as specified by TFRecord.
"""
import math
import os
from pathlib import Path
import struct
import time

from stable_baselines3.common.logger import KVWriter


def crc32c(data):
    crc = 0xffffffff
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ (0x82f63b78 if crc & 1 else 0)
    return crc ^ 0xffffffff


def masked_crc(data):
    crc = crc32c(data)
    return ((crc >> 15 | crc << 17) + 0xa282ead8) & 0xffffffff


def varint(value):
    if value < 0:
        raise ValueError('Event steps must be nonnegative')
    out = bytearray()
    while value > 127:
        out.append((value & 127) | 128)
        value >>= 7
    out.append(value)
    return bytes(out)


def message(field, payload):
    return varint(field*8+2) + varint(len(payload)) + payload


class ScalarEventWriter(KVWriter):
    def __init__(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / f'events.out.tfevents.{time.time_ns()}.{os.getpid()}'
        self.file = self.path.open('wb')
        self._record(b'\x09'+struct.pack('<d', time.time()) + message(3, b'brain.Event:2'))

    def _record(self, event):
        size = struct.pack('<Q', len(event))
        self.file.write(size + struct.pack('<I', masked_crc(size)) + event + struct.pack('<I', masked_crc(event)))

    def write(self, key_values, key_excluded, step=0):
        summary = b''
        for tag, value in sorted(key_values.items()):
            if 'tensorboard' in (key_excluded.get(tag) or ()):
                continue
            if hasattr(value, 'item'):
                try: value = value.item()
                except (ValueError, RuntimeError): continue
            if not isinstance(value, (int, float)):
                continue
            if not math.isfinite(value):
                raise ValueError(f'Nonfinite training log scalar: {tag}')
            payload = message(1, tag.encode('utf-8')) + b'\x15' + struct.pack('<f', value)
            summary += message(1, payload)
        if summary:
            self._record(b'\x09'+struct.pack('<d', time.time()) + b'\x10'+varint(int(step)) + message(5, summary))
        self.file.flush()

    def close(self):
        self.file.close()
