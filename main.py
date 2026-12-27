#!/usr/bin/env python3
"""Exact minimum set cover: U <= 40, M <= 64, bitmask branch-and-bound."""
import os
import sys
sys.setrecursionlimit(10000)


def solve_case(u, masks):
    if u == 0:
        return 0
    full = (1 << u) - 1
    # Dedupe, drop empties, keep only maximal (non-dominated) masks:
    # if A subset of B, A can never beat B in an optimal cover.
    uniq = list({m & full for m in masks if m & full})
    uniq.sort(key=lambda m: -m.bit_count())
    kept = []
    for m in uniq:
        if any(m | k == k for k in kept):
            continue
        kept.append(m)
    masks = kept
    union = 0
    for m in masks:
        union |= m
    if union != full:
        return -1
    # Element -> indices of masks covering it.
    covering = [[] for _ in range(u)]
    for i, m in enumerate(masks):
        mm = m
        while mm:
            b = mm & -mm
            covering[b.bit_length() - 1].append(i)
            mm ^= b

    # Greedy upper bounds (several deterministic tie-breaks).
    def greedy(score):
        uncovered = full
        chosen = 0
        while uncovered:
            best_i, best_s = -1, None
            for i, m in enumerate(masks):
                gain = (m & uncovered).bit_count()
                if gain == 0:
                    continue
                s = score(i, gain)
                if best_s is None or s > best_s:
                    best_s, best_i = s, i
            uncovered &= ~masks[best_i]
            chosen += 1
        return chosen

    sizes = [m.bit_count() for m in masks]
    best = min(
        greedy(lambda i, g: (g, -i)),
        greedy(lambda i, g: (g, i)),
        greedy(lambda i, g: (g * g, -i)),
        greedy(lambda i, g: (g, sizes[i])),
        greedy(lambda i, g: (g, -sizes[i])),
    )

    # co[e] = union of masks covering e (elements coverable together with e).
    co = [0] * u
    for e in range(u):
        c = 0
        for i in covering[e]:
            c |= masks[i]
        co[e] = c

    seen = {}
    lb_cache = {}

    def lower_bound(uncovered):
        cached = lb_cache.get(uncovered)
        if cached is not None:
            return cached
        # Packing bound: greedily pick uncovered elements no two of which
        # any single mask covers; each needs a distinct mask.
        rest = uncovered
        pack = 0
        while rest:
            # Pick element whose co-cover removes the fewest others.
            cand, cand_cost = -1, None
            r = rest
            while r:
                b = r & -r
                e = b.bit_length() - 1
                cost = (co[e] & rest).bit_count()
                if cand_cost is None or cost < cand_cost:
                    cand, cand_cost = e, cost
                    if cost == 1:
                        break
                r ^= b
            pack += 1
            rest &= ~co[cand]
        max_gain = 1
        for m in masks:
            g = (m & uncovered).bit_count()
            if g > max_gain:
                max_gain = g
        ceil_lb = -(-uncovered.bit_count() // max_gain)
        result = pack if pack > ceil_lb else ceil_lb
        lb_cache[uncovered] = result
        return result

    def search(uncovered, depth):
        nonlocal best
        if uncovered == 0:
            if depth < best:
                best = depth
            return
        if depth + lower_bound(uncovered) >= best:
            return
        prev = seen.get(uncovered)
        if prev is not None and prev <= depth:
            return
        seen[uncovered] = depth
        # Branch on the uncovered element covered by fewest masks.
        branch_e, branch_sets = -1, None
        r = uncovered
        while r:
            b = r & -r
            e = b.bit_length() - 1
            sets = covering[e]
            if branch_sets is None or len(sets) < len(branch_sets):
                branch_e, branch_sets = e, sets
                if len(sets) <= 1:
                    break
            r ^= b
        ordered = sorted(
            branch_sets,
            key=lambda i: -(masks[i] & uncovered).bit_count(),
        )
        for i in ordered:
            search(uncovered & ~masks[i], depth + 1)

    search(full, 0)
    return best


def solve_text(text):
    data = list(map(int, text.split()))
    if not data:
        return ""
    pos = 0
    t = data[pos]
    pos += 1
    out = []
    for _ in range(t):
        if pos + 1 >= len(data):
            break
        u, m = data[pos], data[pos + 1]
        pos += 2
        masks = []
        for _ in range(m):
            if pos >= len(data):
                break
            k = data[pos]
            pos += 1
            mask = 0
            for _ in range(k):
                if pos >= len(data):
                    break
                e = data[pos]
                pos += 1
                if 0 <= e < u:
                    mask |= 1 << e
            masks.append(mask)
        out.append(str(solve_case(u, masks)))
    return "\n".join(out) + ("\n" if out else "")


def main():
    in_dir, out_dir = "/input", "/output"
    names = []
    if os.path.isdir(in_dir):
        names = [n for n in sorted(os.listdir(in_dir)) if n.endswith(".in")]
    if names:
        os.makedirs(out_dir, exist_ok=True)
        for name in names:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
                result = solve_text(f.read())
            with open(os.path.join(out_dir, name[:-3] + ".out"), "w",
                      encoding="utf-8") as f:
                f.write(result)
    else:
        sys.stdout.write(solve_text(sys.stdin.read()))


if __name__ == "__main__":
    main()
