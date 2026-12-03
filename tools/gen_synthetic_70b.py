import os
import struct
import time
from pathlib import Path

OUTPUT_PATH = Path(r"C:\Vortex70B\models\dummy_70b.vtx70b")
NUM_LAYERS = 80
LAYER_BYTES = 268 * 1024 * 1024  # 268 MB per layer (~20.94 GiB total)
CHUNK_BYTES = 4 * 1024 * 1024    # 4 MB write buffer for high NVMe throughput

MAGIC_HEAD = 0x5654583730424844  # "VTX70BHD"
MAGIC_TAIL = 0x565458373042544C  # "VTX70BTL"
MARKER_BYTES = 64


def pack_marker(magic: int, layer_id: int, layer_bytes: int) -> bytes:
    return struct.pack("<8Q", magic, layer_id, layer_bytes, 0, 0, 0, 0, 0)


def main() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    total_bytes = NUM_LAYERS * LAYER_BYTES
    print(f"[Vortex-70B] Generating synthetic model: {OUTPUT_PATH}")
    print(f"[Vortex-70B] Layers: {NUM_LAYERS} x {LAYER_BYTES // (1024 * 1024)} MB = {total_bytes / (1024**3):.2f} GiB")

    base_chunk = bytearray(b"\xA5\x5A\x3C\xC3" * (CHUNK_BYTES // 4))
    middle_chunks_count = (LAYER_BYTES // CHUNK_BYTES) - 2

    start_time = time.perf_counter()

    with open(OUTPUT_PATH, "wb", buffering=CHUNK_BYTES) as f:
        for layer_id in range(NUM_LAYERS):
            head_marker = pack_marker(MAGIC_HEAD, layer_id, LAYER_BYTES)
            tail_marker = pack_marker(MAGIC_TAIL, layer_id, LAYER_BYTES)

            first_chunk = bytearray(base_chunk)
            first_chunk[0:MARKER_BYTES] = head_marker
            f.write(first_chunk)

            for _ in range(middle_chunks_count):
                f.write(base_chunk)

            last_chunk = bytearray(base_chunk)
            last_chunk[CHUNK_BYTES - MARKER_BYTES : CHUNK_BYTES] = tail_marker
            f.write(last_chunk)

            if (layer_id + 1) % 10 == 0 or layer_id == NUM_LAYERS - 1:
                elapsed = time.perf_counter() - start_time
                written_gb = ((layer_id + 1) * LAYER_BYTES) / (1024**3)
                speed = written_gb / elapsed if elapsed > 0 else 0.0
                print(f"  -> Progress: {layer_id + 1:2d}/{NUM_LAYERS} layers ({written_gb:5.2f} GiB) | {speed:.2f} GiB/s")

    total_elapsed = time.perf_counter() - start_time
    actual_size = os.path.getsize(OUTPUT_PATH)
    assert actual_size == total_bytes, f"Size mismatch: expected {total_bytes}, got {actual_size}"
    print(f"[Vortex-70B] Done in {total_elapsed:.2f}s. Verified exact size: {actual_size} bytes.")


if __name__ == "__main__":
    main()
