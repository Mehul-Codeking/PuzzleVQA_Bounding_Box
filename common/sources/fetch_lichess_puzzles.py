"""
Fetches and filters the Lichess open puzzle database for mate-in-N puzzles,
N = 1 through 5, writing one CSV per mate length.

Run this on your own machine -- it needs to reach
https://database.lichess.org, which may not be reachable from a sandboxed
environment.

Lichess publishes the full puzzle DB as a single zstd-compressed CSV:
  https://database.lichess.org/lichess_db_puzzle.csv.zst
Columns: PuzzleId, FEN, Moves, Rating, RatingDeviation, Popularity, NbPlays,
Themes, GameUrl, OpeningTags.

`Themes` contains tags like "mateIn1", "mateIn2", ... "mateIn5". A puzzle can
carry more than one theme; this script buckets each row into every mate-in-N
file whose theme it matches (a puzzle will not usually match more than one,
since mate length is close to a structural property of the position, but the
check is per-theme, not exclusive).

IMPORTANT ON DIFFICULTY COVERAGE: the full Lichess DB skews toward lower
ratings for mateIn1 specifically (mate-in-1 is, definitionally, an easy tactic
to spot once you know to look for it) -- your existing mate_in_1.csv has ZERO
puzzles above rating 2000, for example. If chess_generator.py's "hard" band
(>=2000) needs coverage, you may need to either widen the hard band for
mateIn1, or rely on higher mate lengths (which skew harder) to fill that gap.
This script does not fix that distribution -- it only gives you the raw
material to see it and decide.

Usage:
    pip install requests zstandard pandas
    python fetch_lichess_puzzles.py --out-dir . --n 20000
    # writes mate_in_1.csv, mate_in_2.csv, mate_in_3.csv, mate_in_4.csv, mate_in_5.csv

    python fetch_lichess_puzzles.py --out-dir . --mate-lens 1 2 --n 20000
    # only fetch mateIn1 and mateIn2
"""
from __future__ import annotations
import argparse
import io
import os


def main(out_dir: str, n_per_theme: int, mate_lens: list, chunk_size: int):
    import requests
    import zstandard as zstd
    import pandas as pd

    url = "https://database.lichess.org/lichess_db_puzzle.csv.zst"
    themes = {n: f"mateIn{n}" for n in mate_lens}
    print(f"downloading {url} (this file is large, several hundred MB compressed)...")
    print(f"target themes: {list(themes.values())}, up to {n_per_theme} rows each")

    resp = requests.get(url, stream=True)
    resp.raise_for_status()

    dctx = zstd.ZstdDecompressor()
    collected = {n: [] for n in mate_lens}
    counts = {n: 0 for n in mate_lens}

    with dctx.stream_reader(resp.raw) as reader:
        text_stream = io.TextIOWrapper(reader, encoding="utf-8")
        for chunk_i, chunk in enumerate(pd.read_csv(text_stream, chunksize=chunk_size)):
            # split Themes into a token set and check exact membership, not
            # substring containment -- str.contains("mateIn1") would also
            # match inside a hypothetical "mateIn12" tag. Lichess currently
            # tops out at mateIn5 so this has not bitten in practice, but
            # exact-token matching is correct regardless of that coincidence.
            theme_sets = chunk["Themes"].fillna("").str.split()
            for n, theme in themes.items():
                if counts[n] >= n_per_theme:
                    continue
                mask = theme_sets.apply(lambda toks: theme in toks)
                matched = chunk[mask]
                if len(matched):
                    collected[n].append(matched)
                    counts[n] += len(matched)

            if chunk_i % 20 == 0:
                status = ", ".join(f"{themes[n]}={counts[n]}" for n in mate_lens)
                print(f"  chunk {chunk_i}: {status}")

            if all(counts[n] >= n_per_theme for n in mate_lens):
                break

    os.makedirs(out_dir, exist_ok=True)
    for n in mate_lens:
        if not collected[n]:
            print(f"WARNING: no rows found for mateIn{n} -- file not written")
            continue
        df = pd.concat(collected[n]).head(n_per_theme)
        out_path = os.path.join(out_dir, f"mate_in_{n}.csv")
        df.to_csv(out_path, index=False)
        print(f"wrote {len(df)} mateIn{n} puzzles -> {out_path}")

        ratings = df["Rating"].astype(int)
        bands = {"easy (<1200)": (ratings < 1200).sum(),
                 "medium (1200-2000)": ((ratings >= 1200) & (ratings < 2000)).sum(),
                 "hard (>=2000)": (ratings >= 2000).sum()}
        print(f"  rating bands: {bands}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default=".",
                        help="directory to write mate_in_N.csv files into")
    parser.add_argument("--n", type=int, default=20000,
                        help="target rows per mate length (stops early once all reached)")
    parser.add_argument("--mate-lens", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--chunk-size", type=int, default=100_000,
                        help="rows read per pass; lower this if memory is tight")
    args = parser.parse_args()
    main(args.out_dir, args.n, args.mate_lens, args.chunk_size)