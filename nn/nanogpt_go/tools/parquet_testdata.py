# Writes the test files of internal/parquet with pyarrow: the same texts in files with each
# codec (none, snappy, gzip), with and without the dictionary, with data pages v1 and v2,
# with a REQUIRED and an OPTIONAL column, and with several row groups and pages. It also
# writes a file with a null, a file with ZSTD (not supported by the Go reader), a file with
# two columns, and texts.json with the texts.
#
# With --reference FILE, it prints the values of the "text" column of FILE that the
# env-gated test of internal/parquet checks: the rows, the SHA-256 of all texts (each text
# with a "\n" after it), and the SHA-256 and the length of the first and the last text.
#
# python tools/parquet_testdata.py
# python tools/parquet_testdata.py --reference train-00000-of-00080.parquet

import argparse
import hashlib
import json
import os

import pyarrow as pa
import pyarrow.parquet as pq

OUT       = "internal/parquet/testdata"
GROUP     = 7
PAGE_SIZE = 256
BATCH     = 10_000

# The files: name, codec, dictionary, data page version, nullable.
FILES = [
    ("none_plain_v1",   "none",   False, "1.0", False),
    ("snappy_dict_v1",  "snappy", True,  "1.0", False),
    ("snappy_plain_v2", "snappy", False, "2.0", True),
    ("gzip_dict_v2",    "gzip",   True,  "2.0", True),
    ("gzip_plain_v1",   "gzip",   False, "1.0", True),
    ("snappy_dict_v2",  "snappy", True,  "2.0", False),
]


# the texts of the test files: empty texts, texts that are not ASCII, repeats (snappy copies
# with overlap) and a long text
def texts():
    words = [
        "the",
        "parquet",
        "reader",
        "reads",
        "pages",
        "of",
        "text",
    ]
    out = [
        "",
        "a",
        "héllo wörld ✓ 日本語 🙂",
        "abc" * 50,
        "x" * 300,
        "",
    ]
    for i in range(30):
        out.append(" ".join(words[(i + j) % len(words)] for j in range(i % 11 + 1)))
    out.append("long text " * 200)
    out.append("last")
    return out


# the schema of the text column: REQUIRED or OPTIONAL
def schema(nullable):
    return pa.schema([pa.field("text", pa.string(), nullable=nullable)])


# write one test file
def write(name, table, **opts):
    path = os.path.join(OUT, f"{name}.parquet")
    pq.write_table(table, path, row_group_size=GROUP, data_page_size=PAGE_SIZE, **opts)
    print(f"wrote {path}: {os.path.getsize(path)} bytes")


# write all test files and texts.json
def write_all():
    os.makedirs(OUT, exist_ok=True)
    rows = texts()
    for name, codec, dictionary, version, nullable in FILES:
        table = pa.table({"text": rows}, schema=schema(nullable))
        write(name, table, compression=codec, use_dictionary=dictionary,
              data_page_version=version)
    nulls = pa.table({"text": ["a", None, "b"]}, schema=schema(True))
    write("null", nulls, compression="snappy", use_dictionary=False)
    zstd = pa.table({"text": rows}, schema=schema(False))
    write("zstd", zstd, compression="zstd", use_dictionary=False)
    two = pa.table({
        "id":   pa.array(range(len(rows)), pa.int64()),
        "text": pa.array(rows, pa.string()),
    })
    write("two_columns", two, compression="snappy", use_dictionary=True)
    path = os.path.join(OUT, "texts.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    print(f"wrote {path}: {len(rows)} texts")


# print the reference values of the text column of a real file
def reference(path):
    meta = pq.ParquetFile(path).metadata
    col  = meta.row_group(0).column(0)
    print(f"row groups {meta.num_row_groups}, codec {col.compression}, "
          f"encodings {col.encodings}")
    total = hashlib.sha256()
    rows  = 0
    first = None
    last  = None
    for batch in pq.ParquetFile(path).iter_batches(batch_size=BATCH, columns=["text"]):
        for text in batch.column(0).to_pylist():
            raw = text.encode()
            total.update(raw)
            total.update(b"\n")
            if first is None:
                first = raw
            last  = raw
            rows += 1
    print(f"rows {rows}")
    print(f"sha256 {total.hexdigest()}")
    print(f"first {len(first)} {hashlib.sha256(first).hexdigest()}")
    print(f"last {len(last)} {hashlib.sha256(last).hexdigest()}")


# read the command line and write the files, or print the reference values
def main():
    p = argparse.ArgumentParser(description="Write the test files of internal/parquet.")
    p.add_argument("--reference", help="print the reference values of this Parquet file")
    args = p.parse_args()
    if args.reference:
        reference(args.reference)
    else:
        write_all()


if __name__ == "__main__":
    main()
