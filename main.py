"""Exact 0/1 knapsack solver for the make.fun bounty.

Reads the single batch file from /input/<id>.in, writes one maximum
total value per case to /output/<id>.out. Standard library only,
deterministic, no network, no wall-clock decisions.

Per case the solver:
  1. drops items heavier than W and items of value 0;
  2. answers the total value at once when every usable item fits;
  3. picks the cheapest exact method by estimated cost: Pareto
     frontier (with a DP-over-capacity fallback if the frontier grows
     past W//2), DP over value, or meet-in-the-middle (n <= 30).
No dominance pruning: the naive rule is invalid for 0/1 knapsack
(see solve_case).
"""

import os
from bisect import bisect_right

INF = 1 << 62


def dp_capacity(items, W):
    """Max value; dp[c] = best value with weight exactly c.

    NOTE: dp[W] is NOT the answer -- this slice version only fills
    dp up to lim (the running total weight), and dp[c] means weight
    exactly c, so the answer is max(dp) over all reachable weights.
    The textbook descending loop propagates the best value upward to
    dp[W] for free; the slice version does not, so take the max.
    """
    dp = [0] * (W + 1)
    lim = 0
    for w, v in items:
        lim = W if lim + w > W else lim + w
        seg = dp[w:lim + 1]
        add = map(v.__add__, dp[:lim + 1 - w])
        dp[w:lim + 1] = [a if a > b else b for a, b in zip(seg, add)]
    return max(dp)


def frontier_or_capacity(items, W):
    """Exact answer via the Pareto frontier, with a safe fallback.

    The frontier holds every nondominated (weight, value) pair, at most
    one per weight, values strictly increasing with weight, so the last
    pair holds the answer. It beats DP over capacities when the
    frontier stays small (random values, moderate W). But its size is
    not bounded by the case guarantees (it can blow up when value
    tracks weight), so the moment it passes W//2 entries we abandon
    it and run dp_capacity instead; the wasted work is bounded by the
    items processed so far times the threshold.
    """
    thr = W // 2
    if thr < 48:
        thr = 48
    fr = [(0, 0)]
    for w, v in items:
        new = [(sw + w, sv + v) for sw, sv in fr if sw + w <= W]
        merged = sorted(fr + new)
        f = []
        best = -1
        i = 0
        m = len(merged)
        while i < m:
            wgt = merged[i][0]
            val = merged[i][1]
            i += 1
            while i < m and merged[i][0] == wgt:
                val = merged[i][1]  # ascending in value: last is max
                i += 1
            if val > best:
                best = val
                f.append((wgt, val))
        fr = f
        if len(fr) > thr:
            return dp_capacity(items, W)
    return fr[-1][1]


def dp_value(items, W, total_value):
    """Min weight to reach each value; answer is the largest reachable value."""
    dp = [INF] * (total_value + 1)
    dp[0] = 0
    lim = 0
    for w, v in items:
        lim = total_value if lim + v > total_value else lim + v
        seg = dp[v:lim + 1]
        add = map(w.__add__, dp[:lim + 1 - v])
        dp[v:lim + 1] = [a if a < b else b for a, b in zip(seg, add)]
    for value in range(total_value, -1, -1):
        if dp[value] <= W:
            return value
    return 0


def _subsets(items, W):
    subs = [(0, 0)]
    for w, v in items:
        subs += [(sw + w, sv + v) for sw, sv in subs if sw + w <= W]
    return subs


def meet_in_the_middle(items, W):
    half = len(items) // 2
    left = _subsets(items[:half], W)
    right = _subsets(items[half:], W)
    right.sort(key=lambda p: p[0])
    weights = []
    best_values = []
    best = -1
    for w, v in right:
        if v > best:
            best = v
            weights.append(w)
            best_values.append(v)
    ans = 0
    for w1, v1 in left:
        i = bisect_right(weights, W - w1) - 1
        if i >= 0:
            tot = v1 + best_values[i]
            if tot > ans:
                ans = tot
    return ans


def solve_case(items, W):
    """items: usable (weight <= W, value > 0) (weight, value) pairs.

    NOTE: no dominance pruning. The naive rule "drop an item when a
    lighter-or-equal item is worth at least as much" is WRONG for 0/1
    knapsack: the dominating item may already be in the optimal set
    beside the dominated one. Counterexample (public ex1): items
    (4,40), (5,10), (6,30), W=10 -- the optimum 70 takes (4,40) AND
    (6,30), but (6,30) is "dominated" by (4,40). The first draft
    pruned it and answered 40. The DP costs below stay within the
    guaranteed bounds without any pruning, so pruning is skipped.
    """
    total_weight = 0
    total_value = 0
    for w, v in items:
        total_weight += w
        total_value += v
    if total_weight <= W:
        return total_value
    m = len(items)
    if m == 1:
        return items[0][1]
    cost_cap = m * W
    cost_val = m * total_value
    if m <= 30:
        # 2^(m/2) subsets per half; the factor 16 prices Python-level
        # enumeration against the C-speed list-comp DP loops.
        cost_mitm = (1 << (m // 2 + 1)) * 16
        if cost_mitm <= cost_cap and cost_mitm <= cost_val:
            return meet_in_the_middle(items, W)
    if cost_cap <= cost_val:
        return frontier_or_capacity(items, W)
    return dp_value(items, W, total_value)


def main():
    in_dir = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    out_dir = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    names = os.listdir(in_dir)
    name = next(n for n in names if n.endswith('.in'))
    with open(in_dir + '/' + name, 'rb') as f:
        data = f.read()
    nums = list(map(int, data.split()))
    t = nums[0]
    idx = 1
    out = []
    append = out.append
    for _ in range(t):
        n = nums[idx]
        W = nums[idx + 1]
        idx += 2
        items = []
        if W:
            for _ in range(n):
                w = nums[idx]
                v = nums[idx + 1]
                idx += 2
                if w <= W and v:
                    items.append((w, v))
        else:
            idx += 2 * n
        if not items:
            append('0')
        else:
            append(str(solve_case(items, W)))
    os.makedirs(out_dir, exist_ok=True)
    with open(out_dir + '/' + name[:-3] + '.out', 'w') as f:
        f.write('\n'.join(out))
        f.write('\n')


if __name__ == '__main__':
    main()
