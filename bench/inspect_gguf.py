"""Lightweight zero-dependency GGUF header tensor-size breakdown inspector."""
import struct
import sys
from collections import defaultdict
from pathlib import Path

GGUF_TYPE_SIZES = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17),
}


def read_str(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", errors="replace")


def skip_val(f, vtype):
    if vtype in (0, 1, 7):
        f.read(1)
    elif vtype in (2, 3):
        f.read(2)
    elif vtype in (4, 5, 6):
        f.read(4)
    elif vtype in (10, 11, 12):
        f.read(8)
    elif vtype == 8:
        read_str(f)
    elif vtype == 9:
        et = struct.unpack("<I", f.read(4))[0]
        cnt = struct.unpack("<Q", f.read(8))[0]
        if et in (0, 1, 7):
            f.seek(cnt, 1)
        elif et in (2, 3):
            f.seek(cnt * 2, 1)
        elif et in (4, 5, 6):
            f.seek(cnt * 4, 1)
        elif et in (10, 11, 12):
            f.seek(cnt * 8, 1)
        else:
            for _ in range(cnt):
                skip_val(f, et)


def inspect(path: str):
    p = Path(path)
    print(f"\n================ {p.name} ({p.stat().st_size / (1024**3):.2f} GiB) ================")
    with open(p, "rb") as f:
        magic = f.read(4)
        assert magic == b"GGUF", f"Bad magic {magic}"
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        kv_interesting = {}
        for _ in range(n_kv):
            k = read_str(f)
            vt = struct.unpack("<I", f.read(4))[0]
            if k in (
                "general.architecture",
                "general.name",
                "qwen4exp.block_count",
                "qwen4exp.expert_count",
                "qwen4exp.expert_used_count",
                "qwen4exp.nextn_predict_layers",
                "muse_glimmer.block_count",
                "muse_glimmer.attention.sliding_window",
            ) and vt in (4, 5, 6, 8, 10):
                if vt == 8:
                    kv_interesting[k] = read_str(f)
                elif vt in (4, 5):
                    kv_interesting[k] = struct.unpack("<I" if vt == 4 else "<i", f.read(4))[0]
                elif vt == 6:
                    kv_interesting[k] = struct.unpack("<f", f.read(4))[0]
                elif vt == 10:
                    kv_interesting[k] = struct.unpack("<Q", f.read(8))[0]
            else:
                skip_val(f, vt)

        tensors = []
        for _ in range(n_tensors):
            name = read_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            ttype, off = struct.unpack("<IQ", f.read(12))
            tensors.append((name, dims, ttype, off))

    # Compute exact byte sizes using offsets (sorted)
    tensors_sorted = sorted(tensors, key=lambda x: x[3])
    # Exact formula from type table (fallback to offset delta)
    groups = defaultdict(int)
    layer_bytes = defaultdict(int)
    exps_per_layer = defaultdict(int)
    non_exps_per_layer = defaultdict(int)
    type_counts = defaultdict(int)

    for idx, (name, dims, ttype, off) in enumerate(tensors_sorted):
        nelem = 1
        for d in dims:
            nelem *= d
        if ttype in GGUF_TYPE_SIZES:
            tname, blk, bsz = GGUF_TYPE_SIZES[ttype]
            nbytes = (nelem // blk) * bsz
        else:
            tname = f"T{ttype}"
            nbytes = (tensors_sorted[idx + 1][3] - off) if idx + 1 < len(tensors_sorted) else 0
        type_counts[tname] += 1

        if "per_layer_token_embd" in name:
            grp = "engram_ple"
        elif name.startswith("token_embd"):
            grp = "token_embd"
        elif name.startswith("output"):
            grp = "output_head"
        elif "nextn" in name or (name.startswith("blk.40.") or name.startswith("blk.41.")):
            grp = "mtp_nextn"
        elif "_exps" in name:
            grp = "routed_moe_exps"
        elif "_shexp" in name:
            grp = "shared_experts"
        elif "ssm" in name or "gdn" in name:
            grp = "gdn_linear_attn"
        elif "attn" in name or "index" in name:
            grp = "attention_qsa"
        elif "hc_" in name or "ple_" in name:
            grp = "hc_and_ple_proj"
        elif "ffn" in name:
            grp = "dense_ffn"
        else:
            grp = "other"
        groups[grp] += nbytes

        if name.startswith("blk."):
            il = int(name.split(".")[1])
            layer_bytes[il] += nbytes
            if "_exps" in name:
                exps_per_layer[il] += nbytes
            else:
                non_exps_per_layer[il] += nbytes

    print("Meta:", kv_interesting)
    print("Types:", dict(sorted(type_counts.items())))
    tot = sum(groups.values())
    print("\n--- TENSOR GROUP BREAKDOWN (MiB) ---")
    for g, b in sorted(groups.items(), key=lambda kv: -kv[1]):
        print(f"  {g:22s}: {b / (1024**2):8.1f} MiB ({100.0 * b / max(tot, 1):5.1f}%)")
    print(f"  {'TOTAL':22s}: {tot / (1024**2):8.1f} MiB")

    if layer_bytes:
        nls = sorted(layer_bytes.keys())
        print(f"\nLayers: {nls[0]}..{nls[-1]} ({len(nls)} blocks)")
        print(
            f"  Avg total/layer: {sum(layer_bytes.values())/len(nls)/(1024**2):.1f} MiB | "
            f"Avg routed_exps/layer: {sum(exps_per_layer.values())/len(nls)/(1024**2):.1f} MiB | "
            f"Avg hot_spine/layer: {sum(non_exps_per_layer.values())/len(nls)/(1024**2):.1f} MiB"
        )
        # Print first 5 and last 3 layers
        sample_ls = nls[:5] + (["..."] if len(nls) > 8 else []) + nls[-3:]
        for il in sample_ls:
            if il == "...":
                print("  ...")
                continue
            print(
                f"  blk.{il:2d}: total={layer_bytes[il]/(1024**2):6.1f} MiB "
                f"(spine={non_exps_per_layer[il]/(1024**2):5.1f}, exps={exps_per_layer[il]/(1024**2):6.1f})"
            )


if __name__ == "__main__":
    for p in sys.argv[1:]:
        inspect(p)
