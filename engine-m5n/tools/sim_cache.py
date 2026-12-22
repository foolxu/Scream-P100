# sim_cache.py TRACE CAP [GEN]: the experts' VRAM cache policies on a pick trace (int32 layer, 10 int32 experts per record, 28
# records a token): the engine's LRU (the coldest slot no pick of this layer holds), LFU with decay, an LRU with a frequency
# guard (SLRU), and Belady's optimum (evict the one used farthest ahead: the ceiling of any policy). GEN: count only the last
# GEN tokens' picks (the cache still sees all of them).
import sys, collections, heapq
import numpy as np
a = np.fromfile(sys.argv[1], dtype=np.int32).reshape(-1, 11)
CAP = int(sys.argv[2]); NL = 28
toks = len(a) // NL
gen = int(sys.argv[3]) if len(sys.argv) > 3 else toks
first = (toks - gen) * NL
keys = [[int(r[0]) * 512 + int(e) for e in r[1:]] for r in a]

def run(policy):
    hits = miss = 0
    for li, ks in enumerate(keys):
        cnt = li >= first
        h, m = policy(li, ks)
        if cnt: hits += h; miss += m
    return hits / (hits + miss)

def lru():
    od = collections.OrderedDict()
    def step(li, ks):
        h = m = 0
        mine = set()
        for k in ks:
            if k in od:
                od.move_to_end(k); h += 1
            else:
                m += 1
                if len(od) >= CAP:
                    for c in od:
                        if c not in mine:
                            del od[c]; break
                od[k] = 1
            mine.add(k)
        return h, m
    return step

def lfu(decay):
    f = collections.defaultdict(float); t = [0]; inc = [1.0]
    cache = set(); last = {}
    def step(li, ks):
        h = m = 0
        inc[0] /= decay    # aging: newer uses weigh more
        for k in ks:
            f[k] += inc[0]; last[k] = li
            if k in cache: h += 1
            else:
                m += 1
                if len(cache) >= CAP:
                    v = min((c for c in cache if c not in ks), key=lambda c: (f[c], last[c]))
                    cache.discard(v)
                cache.add(k)
        return h, m
    return step

def opt():
    nxt = [None] * len(keys)
    pos = {}
    for li in range(len(keys) - 1, -1, -1):
        nxt[li] = [pos.get(k, 10**9) for k in keys[li]]
        for k in keys[li]: pos[k] = li
    cache = {}; heap = []
    def step(li, ks):
        h = m = 0
        for k, nu in zip(ks, nxt[li]):
            if k in cache: h += 1
            else:
                m += 1
                if len(cache) >= CAP:
                    while True:
                        negnu, c = heapq.heappop(heap)
                        if c in cache and cache[c] == -negnu and c not in ks:
                            del cache[c]; break
                        if c in ks and c in cache and cache[c] == -negnu:
                            heapq.heappush(heap, (negnu, c)); 
                            # (rare: the farthest is a pick of this layer) take the next one
                            negnu2, c2 = heapq.heappop(heap); heapq.heappush(heap, (negnu, c))
                            if c2 in cache and cache[c2] == -negnu2: del cache[c2]; break
            cache[k] = nu; heapq.heappush(heap, (-nu, k))
        return h, m
    return step

print(f"{sys.argv[1]}: {toks} tokens, counted the last {gen}, capacity {CAP} of {NL*512}")
print(f"  LRU (engine)      {100*run(lru()):.2f} %")
for d in (1.0, 1.002, 1.01):
    print(f"  LFU decay {d:<6}  {100*run(lfu(d)):.2f} %")
print(f"  Belady (ceiling)  {100*run(opt()):.2f} %")
