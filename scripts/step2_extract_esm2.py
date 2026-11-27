"""Per-residue ESM-2 embeddings for every Davis row, in the same layout as davis_t_feature.npy.

Each distinct sequence is embedded once and the rows share that array, so the file stays small.
ESM-2 was trained on crops of at most 1022 residues; longer kinases are embedded with
overlapping 1022-residue windows (stride 511) and the overlapping positions are averaged.

Run on a GPU machine from the EviDTI repo root:
    python extract_esm2.py --model esm2_t33_650M_UR50D
"""
import argparse

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

WINDOW, STRIDE = 1022, 511


def embed(seq, model, batch_converter, layer, device):
    L = len(seq)
    starts = [0] if L <= WINDOW else list(range(0, L - WINDOW, STRIDE)) + [L - WINDOW]
    acc = np.zeros((L, model.embed_dim), dtype=np.float32)
    cnt = np.zeros((L, 1), dtype=np.float32)
    for s in starts:
        chunk = seq[s:s + WINDOW]
        _, _, toks = batch_converter([("p", chunk)])
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            rep = model(toks.to(device), repr_layers=[layer])["representations"][layer]
        acc[s:s + len(chunk)] += rep[0, 1:len(chunk) + 1].float().cpu().numpy()   # drop BOS/EOS
        cnt[s:s + len(chunk)] += 1
    return acc / cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="dataset/davis/davis_total_cid_unid.csv")
    ap.add_argument("--out", default="dataset/davis/davis_t_feature_esm2.npy")
    ap.add_argument("--model", default="esm2_t33_650M_UR50D")
    ap.add_argument("--dtype", default="float16", choices=["float32", "float16"],
                    help="float16 halves disk/RAM; the model casts features to float32 anyway")
    args = ap.parse_args()

    import esm
    model, alphabet = getattr(esm.pretrained, args.model)()
    layer = model.num_layers
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.eval().to(device)
    batch_converter = alphabet.get_batch_converter()

    df = pd.read_csv(args.csv)
    seqs = df["seq"].astype(str)
    cache = {}
    for s in tqdm(sorted(seqs.unique(), key=len), desc="unique sequences"):
        cache[s] = embed(s, model, batch_converter, layer, device).astype(args.dtype)

    rows = np.empty(len(df), dtype=object)
    for i, s in enumerate(seqs):
        rows[i] = cache[s]                       # shared reference -> pickled once
    np.save(args.out, rows, allow_pickle=True)
    lens = [len(s) for s in cache]
    print(f"{len(cache)} unique sequences (max length {max(lens)}, "
          f"{sum(l > WINDOW for l in lens)} longer than {WINDOW}); dim {model.embed_dim}; "
          f"saved {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
