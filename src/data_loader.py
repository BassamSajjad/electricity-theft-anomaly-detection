"""Member 1: load the SGCC dataset, sample customers and split them."""
import struct
import zlib
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def extract_sgcc(folder="data") -> Path:
    """Join data.z01 + data.z02 + data.zip and unpack data.csv.

    Some unzip tools reject this split archive, so we decompress it directly.
    """
    folder = Path(folder)
    out = folder / "data.csv"
    blob = b"".join((folder / n).read_bytes() for n in ("data.z01", "data.z02", "data.zip"))
    start = blob.find(b"PK\x03\x04")                       # header of the zipped file
    name_len, extra_len = struct.unpack("<HH", blob[start + 26:start + 30])
    inflater = zlib.decompressobj(-15)                     # raw "deflate" stream
    data = inflater.decompress(blob[start + 30 + name_len + extra_len:])
    if not inflater.eof:
        raise ValueError("Archive is incomplete; download all three parts again.")
    out.write_bytes(data)
    return out


def load_data(path):
    """Return (ids, flags, values). values: rows = customers, columns = dates in time order."""
    df = pd.read_csv(path)
    ids = df.pop("CONS_NO").to_numpy()
    flags = df.pop("FLAG").to_numpy().astype(int)          # 1 = theft, 0 = normal
    df.columns = pd.to_datetime(df.columns)
    # The raw file orders dates as text (Jan 1, Jan 10, Jan 11 ...), so sort them.
    return ids, flags, df.sort_index(axis=1).astype("float32")


def sample_customers(ids, flags, values, n, seed):
    """Stratified sample: keeps the same theft ratio as the full dataset."""
    if not n or n >= len(ids):
        return ids, flags, values
    keep, _ = train_test_split(range(len(ids)), train_size=n, stratify=flags, random_state=seed)
    return ids[keep], flags[keep], values.iloc[keep]


def split_customers(flags, val_size, test_size, seed):
    """Customer-wise split: one customer appears in exactly one of the three sets."""
    idx = list(range(len(flags)))
    rest, test = train_test_split(idx, test_size=test_size, stratify=flags, random_state=seed)
    train, val = train_test_split(rest, test_size=val_size / (1 - test_size),
                                  stratify=flags[rest], random_state=seed)
    return {"train": train, "val": val, "test": test}


if __name__ == "__main__":
    print("Created", extract_sgcc())
