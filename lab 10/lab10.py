import os, heapq
from collections import Counter
import cv2
import numpy as np
import matplotlib.pyplot as plt


class Node:
    def __init__(self, symbol=None, freq=0, left=None, right=None):
        self.symbol = symbol
        self.freq = freq
        self.left = left
        self.right = right

    def __lt__(self, other):
        return self.freq < other.freq


# ---------------- Image loading ----------------
def load_image():
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(here, "image.jpg"),
        os.path.join(os.path.dirname(here), "image.jpg"),
    ]
    for p in candidates:
        img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if img is not None:
            return img, p
    return np.zeros((100, 100), np.uint8), "synthetic (no image.jpg found)"


def image_bytes(img):
    return bytes(img.flatten())


# ---------------- Huffman coding ----------------
def build_huffman(data):
    freq = Counter(data)
    heap = [Node(k, v) for k, v in freq.items()]
    heapq.heapify(heap)
    if len(heap) == 1:
        only = heap[0]
        return freq, {only.symbol: "0"}
    while len(heap) > 1:
        a = heapq.heappop(heap)
        b = heapq.heappop(heap)
        heapq.heappush(heap, Node(freq=a.freq + b.freq, left=a, right=b))
    codes = {}

    def walk(n, s):
        if n.symbol is not None:
            codes[n.symbol] = s or "0"
            return
        walk(n.left, s + "0")
        walk(n.right, s + "1")

    walk(heap[0], "")
    return freq, codes


def huffman_encode(data):
    freq, codes = build_huffman(data)
    bits = "".join(codes[b] for b in data)
    return freq, codes, bits


def plot_huffman(freq, codes, outdir):
    symbols = sorted(freq.keys())
    lengths = [len(codes[s]) for s in symbols]
    freqs = [freq[s] for s in symbols]
    fig, ax1 = plt.subplots(figsize=(9, 4))
    ax1.bar(symbols, freqs, color="steelblue", alpha=0.6, label="Frequency")
    ax1.set_xlabel("Pixel value (symbol)")
    ax1.set_ylabel("Frequency", color="steelblue")
    ax2 = ax1.twinx()
    ax2.plot(symbols, lengths, color="crimson", marker=".", linewidth=1)
    ax2.set_ylabel("Huffman code length (bits)", color="crimson")
    plt.title("Huffman Coding: symbol frequency vs. code length")
    fig.tight_layout()
    path = os.path.join(outdir, "huffman_plot.png")
    plt.savefig(path, dpi=150)
    plt.show()
    plt.close(fig)
    return path


# ---------------- Arithmetic coding (chunked, numerically safe) ----------------
# NOTE: naive arithmetic coding that folds an entire image into ONE float
# underflows float64 precision after only a few dozen symbols (the [lo,hi)
# interval shrinks geometrically and hits 0). We chunk the stream so every
# chunk gets its own well-conditioned interval.
def build_arith_table(data):
    freq = Counter(data)
    total = sum(freq.values())
    table = {}
    low = 0.0
    for k in sorted(freq):
        v = freq[k]
        table[k] = (low, low + v / total)
        low += v / total
    return freq, table


def arithmetic_encode_chunk(chunk, table):
    lo, hi = 0.0, 1.0
    for b in chunk:
        l, h = table[b]
        span = hi - lo
        hi = lo + span * h
        lo = lo + span * l
    return (lo + hi) / 2


def arithmetic_encode(data, chunk_size=12):
    freq, table = build_arith_table(data)
    values = [
        arithmetic_encode_chunk(data[i:i + chunk_size], table)
        for i in range(0, len(data), chunk_size)
    ]
    return freq, table, values


def plot_arithmetic(values, outdir):
    fig = plt.figure(figsize=(9, 4))
    plt.plot(values[:200], color="darkorange", linewidth=0.8)
    plt.title("Arithmetic Coding: encoded value per chunk (first 200 chunks)")
    plt.xlabel("Chunk index")
    plt.ylabel("Encoded value in [0,1)")
    plt.tight_layout()
    path = os.path.join(outdir, "arithmetic_plot.png")
    plt.savefig(path, dpi=150)
    plt.show()
    plt.close(fig)
    return path


def plot_arithmetic_interval(chunk, table, outdir):
    lo, hi = 0.0, 1.0
    los, his = [lo], [hi]
    for b in chunk:
        l, h = table[b]
        span = hi - lo
        hi = lo + span * h
        lo = lo + span * l
        los.append(lo)
        his.append(hi)
    fig = plt.figure(figsize=(9, 4))
    xs = range(len(los))
    plt.fill_between(xs, los, his, step="pre", alpha=0.4, color="teal")
    plt.plot(xs, los, color="teal", label="low")
    plt.plot(xs, his, color="darkgreen", label="high")
    plt.title("Arithmetic Coding: interval narrowing (one chunk)")
    plt.xlabel("Symbol step")
    plt.ylabel("Interval bound")
    plt.legend()
    plt.tight_layout()
    path = os.path.join(outdir, "arithmetic_interval_plot.png")
    plt.savefig(path, dpi=150)
    plt.show()
    plt.close(fig)
    return path


# ---------------- RLE coding ----------------
def rle_encode(data):
    if not data:
        return []
    out = []
    prev, cnt = data[0], 1
    for b in data[1:]:
        if b == prev:
            cnt += 1
        else:
            out.append((prev, cnt))
            prev, cnt = b, 1
    out.append((prev, cnt))
    return out


def plot_rle(rle, outdir):
    runs = [r[1] for r in rle]
    fig = plt.figure(figsize=(9, 4))
    plt.plot(runs[:500], color="purple", linewidth=0.8)
    plt.title("RLE Coding: run lengths (first 500 runs)")
    plt.xlabel("Run index")
    plt.ylabel("Run length")
    plt.tight_layout()
    path = os.path.join(outdir, "rle_plot.png")
    plt.savefig(path, dpi=150)
    plt.show()
    plt.close(fig)
    return path


# ---------------- LZW coding ----------------
def lzw_encode(data):
    dictionary = {bytes([i]): i for i in range(256)}
    next_code = 256
    w = b""
    out = []
    dict_growth = []
    for byte in data:
        c = bytes([byte])
        wc = w + c
        if wc in dictionary:
            w = wc
        else:
            out.append(dictionary[w])
            dictionary[wc] = next_code
            next_code += 1
            w = c
        dict_growth.append(len(dictionary))
    if w:
        out.append(dictionary[w])
    return out, dict_growth


def plot_lzw(out_codes, dict_growth, outdir):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(dict_growth, color="seagreen")
    axes[0].set_title("LZW dictionary size growth")
    axes[0].set_xlabel("Input byte index")
    axes[0].set_ylabel("Dictionary size")
    axes[1].plot(out_codes[:500], color="firebrick", linewidth=0.7)
    axes[1].set_title("LZW output codes (first 500)")
    axes[1].set_xlabel("Code index")
    axes[1].set_ylabel("Code value")
    plt.tight_layout()
    path = os.path.join(outdir, "lzw_plot.png")
    plt.savefig(path, dpi=150)
    plt.show()
    plt.close(fig)
    return path


# ---------------- Block coding ----------------
def block_encode(img, block_size=8):
    h, w = img.shape
    n_by, n_bx = (h + block_size - 1) // block_size, (w + block_size - 1) // block_size
    blocks = []
    means = np.zeros((n_by, n_bx))
    for by, y in enumerate(range(0, h, block_size)):
        for bx, x in enumerate(range(0, w, block_size)):
            blk = img[y:y + block_size, x:x + block_size]
            blocks.append(blk.copy())
            means[by, bx] = blk.mean()
    return blocks, means


def plot_blocks(img, means, block_size, outdir):
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(img, cmap="gray")
    h, w = img.shape
    for y in range(0, h, block_size):
        axes[0].axhline(y, color="red", linewidth=0.3)
    for x in range(0, w, block_size):
        axes[0].axvline(x, color="red", linewidth=0.3)
    axes[0].set_title(f"Original + {block_size}x{block_size} block grid")
    axes[1].imshow(means, cmap="gray")
    axes[1].set_title("Block-mean approximation")
    plt.tight_layout()
    path = os.path.join(outdir, "block_plot.png")
    plt.savefig(path, dpi=150)
    plt.show()
    plt.close(fig)
    return path


# ---------------- Main ----------------
def main():
    img, path = load_image()
    print("Source image:", path, "| shape:", img.shape)
    data = image_bytes(img)
    outdir = os.path.dirname(os.path.abspath(__file__))

    # Huffman
    freq, codes, huff_bits = huffman_encode(data)
    huff_bytes = len(huff_bits) / 8
    print(f"[Huffman]    unique symbols={len(freq)}  encoded={huff_bytes:.0f} bytes "
          f"(raw={len(data)} bytes)")
    plot_huffman(freq, codes, outdir)

    # Arithmetic
    _, table, values = arithmetic_encode(data, chunk_size=12)
    arith_bytes = len(values) * 4  # store each chunk value as a 32-bit float
    print(f"[Arithmetic] chunks={len(values)} (chunk_size=12)  encoded≈{arith_bytes} bytes")
    plot_arithmetic(values, outdir)
    plot_arithmetic_interval(data[:12], table, outdir)

    # RLE
    rle = rle_encode(data)
    rle_bytes = len(rle) * 2  # (value, count) pair, 1 byte each (assumes count<256)
    print(f"[RLE]        runs={len(rle)}  encoded≈{rle_bytes} bytes")
    plot_rle(rle, outdir)

    # LZW
    lzw_codes, growth = lzw_encode(data)
    lzw_bytes = len(lzw_codes) * 2  # 12-16 bit codes rounded to 2 bytes
    print(f"[LZW]        codes={len(lzw_codes)}  final dict size={growth[-1] if growth else 256}  "
          f"encoded≈{lzw_bytes} bytes")
    plot_lzw(lzw_codes, growth, outdir)

    # Block coding
    block_size = 8
    blocks, means = block_encode(img, block_size)
    print(f"[Block]      block_size={block_size}  num blocks={len(blocks)}")
    plot_blocks(img, means, block_size, outdir)

    # Summary comparison
    sizes = {
        "Raw": len(data),
        "Huffman": huff_bytes,
        "Arithmetic": arith_bytes,
        "RLE": rle_bytes,
        "LZW": lzw_bytes,
    }
    fig = plt.figure(figsize=(8, 4))
    plt.bar(sizes.keys(), sizes.values(),
            color=["gray", "steelblue", "darkorange", "purple", "firebrick"])
    plt.ylabel("Encoded size (bytes)")
    plt.title("Compression comparison")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "compression_comparison.png"), dpi=150)
    plt.show()
    plt.close(fig)

    print("\nAll plots saved next to this script:")
    for f in ["huffman_plot.png", "arithmetic_plot.png", "arithmetic_interval_plot.png",
              "rle_plot.png", "lzw_plot.png", "block_plot.png", "compression_comparison.png"]:
        print(" -", os.path.join(outdir, f))


if __name__ == "__main__":
    main()