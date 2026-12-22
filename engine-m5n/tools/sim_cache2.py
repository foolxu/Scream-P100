# sim_cache2.py TRACE CAP [GEN]: ARC and LRU-2 against the engine's LRU on an expert pick trace (see sim_cache.py)
import sys, collections, heapq
import numpy as np
a = np.fromfile(sys.argv[1], dtype=np.int32).reshape(-1, 11)
CAP = int(sys.argv[2]); NL = 28
toks = len(a) // NL
gen = int(sys.argv[3]) if len(sys.argv) > 3 else toks
first = (toks - gen) * NL
keys = [[int(r[0]) * 512 + int(e) for e in r[1:]] for r in a]

def run(access):
    hits = miss = 0
    for li, ks in enumerate(keys):
        for k in ks:
            h = access(k, li)
            if li >= first:
                hits += h; miss += 1 - h
    return 100 * hits / (hits + miss)

def lru():
    od = collections.OrderedDict()
    def acc(k, li):
        if k in od:
            od.move_to_end(k); return 1
        if len(od) >= CAP: od.popitem(last=False)
        od[k] = 1; return 0
    return acc

def arc():
    T1, T2, B1, B2 = (collections.OrderedDict() for _ in range(4)); p = [0.0]
    def replace(k):
        if T1 and (len(T1) > p[0] or (k in B2 and len(T1) == p[0])):
            old, _ = T1.popitem(last=False); B1[old] = 1
        else:
            old, _ = T2.popitem(last=False); B2[old] = 1
    def acc(k, li):
        if k in T1:
            del T1[k]; T2[k] = 1; return 1
        if k in T2:
            T2.move_to_end(k); return 1
        if k in B1:
            p[0] = min(CAP, p[0] + max(1, len(B2) / max(1, len(B1)))); replace(k); del B1[k]; T2[k] = 1; return 0
        if k in B2:
            p[0] = max(0, p[0] - max(1, len(B1) / max(1, len(B2)))); replace(k); del B2[k]; T2[k] = 1; return 0
        if len(T1) + len(B1) == CAP:
            if len(T1) < CAP: B1.popitem(last=False); replace(k)
            else: T1.popitem(last=False)
        elif len(T1) + len(B1) < CAP and len(T1) + len(T2) + len(B1) + len(B2) >= CAP:
            if len(T1) + len(T2) + len(B1) + len(B2) == 2 * CAP: B2.popitem(last=False)
            replace(k)
        T1[k] = 1; return 0
    return acc

def lru2():
    hist = {}; cache = set(); heap = []; t = [0]
    def acc(k, li):
        t[0] += 1
        t1, t2 = hist.get(k, (-1, -1))
        hist[k] = (t[0], t1)
        if k in cache:
            heapq.heappush(heap, (t1, t[0], k)); return 1   # key by the previous use (backward 2-distance)
        if len(cache) >= CAP:
            while True:
                kp, kt, v = heapq.heappop(heap)
                if v in cache and hist[v][1] == kp and hist[v][0] == kt:
                    cache.discard(v); break
        cache.add(k); heapq.heappush(heap, (t1, t[0], k)); return 0
    return acc

print(f"{sys.argv[1].split('/')[-1]}: {toks} tokens, the last {gen} counted, capacity {CAP}")
print(f"  LRU   {run(lru()):.2f} %   ARC   {run(arc()):.2f} %   LRU-2 {run(lru2()):.2f} %")
