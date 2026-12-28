"""Member 1: load the SGCC dataset, sample customers and split them."""
import re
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


SYNONYMS = {
    "id": ["cons no", "consumer no", "consumer number", "consumer id", "customer id",
           "customer no", "customer number", "cust id", "client id", "account no",
           "account number", "account id", "meter id", "meter no", "meter number",
           "reference no", "user id", "id"],
    "flag": ["flag", "theft", "is theft", "theft flag", "theft status", "fraud",
             "is fraud", "fraud flag", "label", "target", "class", "anomaly", "is anomaly"],
    "date": ["date", "reading date", "read date", "day", "timestamp", "datetime",
             "date time", "time"],
    "usage": ["consumption", "usage", "kwh", "units", "units consumed", "energy",
              "energy consumption", "electricity consumption", "daily consumption",
              "reading", "meter reading", "load"],
}

LABELS = {"1": 1, "yes": 1, "y": 1, "true": 1, "theft": 1, "fraud": 1,
          "0": 0, "no": 0, "n": 0, "false": 0, "normal": 0}


def clean(name):
    name = re.sub("kwh", "kwh", str(name), flags=re.I)
    name = re.sub(r"([a-z])([A-Z])", r"\1 \2", name)
    return " ".join(re.findall(r"[a-z0-9]+", name.lower()))


def find_column(columns, role):
    names = {c: clean(c) for c in columns}
    squashed = {c: n.replace(" ", "") for c, n in names.items()}

    # earlier synonyms take priority
    for word in SYNONYMS[role]:
        hits = [c for c in columns if squashed[c] == word.replace(" ", "")]
        if len(hits) == 1:
            return hits[0]
        if hits:
            raise ValueError(f"Several columns look like '{role}': {hits}")

    # headings with extra words, e.g. "Consumption (kWh)"
    hits = [c for c in columns
            if any(f" {word} " in f" {names[c]} " for word in SYNONYMS[role])]
    if len(hits) > 1:
        raise ValueError(f"Several columns look like '{role}': {hits}")
    return hits[0] if hits else None


def date_columns(columns, dayfirst=None):
    pattern = re.compile(r"\d{1,4}[-/. ]\w{1,9}[-/. ]\d{1,4}")
    found = [c for c in columns if pattern.search(str(c))]
    if not found:
        return {}
    text = [pattern.search(str(c)).group() for c in found]
    parsed = parse_dates(pd.Series(text), dayfirst)
    return {c: d for c, d in zip(found, parsed) if pd.notna(d)}


def parse_dates(text, dayfirst=None):
    text = text.astype(str).str.strip()
    year_first = text.str.match(r"\d{4}").all()
    if dayfirst is None:
        first = pd.to_numeric(text.str.extract(r"^(\d{1,2})\D")[0], errors="coerce")
        dayfirst = bool((first > 12).any())
    return pd.to_datetime(text, format="mixed", errors="coerce",
                          dayfirst=dayfirst and not year_first)


def to_labels(column):
    text = column.astype(str).str.strip().str.lower().str.replace(r"\.0$", "", regex=True)
    labels = text.map(LABELS)
    if labels.isna().any():
        raise ValueError(f"Unknown theft labels: {sorted(text[labels.isna()].unique())[:5]}")
    return labels.astype(int)


def load_data(path, columns=None, dayfirst=None):
    """Return (ids, flags, values). values: rows = customers, columns = dates in time order.

    Works with one column per date, or one row per customer per date.
    Pass columns={"id": "...", "flag": "..."} to override the automatic choice.
    """
    df = pd.read_csv(path)
    chosen = dict(columns or {})
    missing = [c for c in chosen.values() if c not in df.columns]
    if missing:
        raise ValueError(f"Columns not in file: {missing}")

    dates = date_columns([c for c in df.columns if c not in chosen.values()], dayfirst)
    roles = ["id", "flag"] if len(dates) > 1 else ["id", "flag", "date", "usage"]

    for role in roles:
        if role not in chosen:
            free = [c for c in df.columns if c not in chosen.values() and c not in dates]
            chosen[role] = find_column(free, role)
        if chosen[role] is None:
            raise ValueError(f"No '{role}' column found. Headings: {list(df.columns[:10])}. "
                             f"Add a synonym or pass columns={{'{role}': 'your heading'}}.")

    print("Using columns:", {r: chosen[r] for r in roles})
    if df[chosen["id"]].isna().any():
        raise ValueError("Some rows have no customer id.")
    flags = to_labels(df[chosen["flag"]])

    if len(dates) > 1:
        if df[chosen["id"]].duplicated().any():
            raise ValueError("Duplicate customer ids in a one-row-per-customer file.")
        ids = df[chosen["id"]].to_numpy()
        values = df[list(dates)].apply(pd.to_numeric, errors="coerce")
        values.columns = pd.DatetimeIndex(dates.values())
    else:
        long = pd.DataFrame({
            "id": df[chosen["id"]],
            "date": parse_dates(df[chosen["date"]], dayfirst).dt.normalize(),
            "usage": pd.to_numeric(df[chosen["usage"]], errors="coerce"),
            "flag": flags,
        })
        if long["date"].isna().any():
            raise ValueError("Some dates could not be read.")
        # several readings in one day are added up
        daily = long.groupby(["id", "date"])["usage"].sum(min_count=1)
        values = daily.unstack("date")
        values = values.reindex(columns=pd.date_range(long["date"].min(), long["date"].max()))
        flags = long.groupby("id")["flag"].max().loc[values.index]
        ids = values.index.to_numpy()
        values = values.reset_index(drop=True)

    return ids, flags.to_numpy(), values.sort_index(axis=1).astype("float32")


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
