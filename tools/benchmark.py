"""물리 시뮬레이터 없이 Palletizer 를 측정하는 벤치마크.

대회 데이터 대신 합성 시퀀스(각 변을 U(lo, hi) m 에서 뽑거나, 그렇게 만든 규격 k종을 반복)를
만들어 algorithm.Palletizer 를 돌리고 다음을 출력한다.
  - 적재율(놓은 박스 총부피 / 팔레트 부피), 놓은 박스 수, 처리 시간
  - 정적 검사 위반 수: 겹침, 팔레트 경계·높이 이탈, 지지율 60% 미만, 무게중심 미지지
Isaac Sim 물리 판정을 대신하지는 않는다.
algorithm.py 옆에 대회 제공 buffer_manager.py 가 있어야 실행된다(저장소 미포함).

사용: python tools/benchmark.py "assignment2/templete code" --lo <m> --hi <m> [--seeds 10] [--types 0] [--guard 45]"""
import argparse, json, random, sys, time, importlib

ap = argparse.ArgumentParser()
ap.add_argument("algdir")
ap.add_argument("--seeds", type=int, default=10)
ap.add_argument("--n", type=int, default=250)
ap.add_argument("--lo", type=float, required=True, help="박스 한 변 최소(m)")
ap.add_argument("--hi", type=float, required=True, help="박스 한 변 최대(m)")
ap.add_argument("--buffer", type=int, default=10)
ap.add_argument("--json", default=None)
ap.add_argument("--guard", type=float, default=None, help="TIME_GUARD_S 덮어쓰기")
ap.add_argument("--dump", default=None)
ap.add_argument("--types", type=int, default=0, help="0=연속 랜덤, k>0=랜덤 규격 k종 반복")
a = ap.parse_args()
sys.path.insert(0, a.algdir)
alg = importlib.import_module("algorithm")

L, W, H = 1.2, 1.0, 1.25
if a.guard is not None: alg.Palletizer.TIME_GUARD_S = a.guard
SEQS = {}

def gen(seed):
    r = random.Random(seed)
    out = []
    kinds = [[round(r.uniform(a.lo, a.hi), 3) for _ in range(3)] for _ in range(a.types)]
    for i in range(a.n):
        s = list(r.choice(kinds)) if kinds else [round(r.uniform(a.lo, a.hi), 3) for _ in range(3)]
        out.append({"step": i, "id": i, "type": -1, "type_name": "r", "size": s,
                    "mass": round(s[0] * s[1] * s[2] * 400, 2)})
    return out

def check(seq):
    """정적 검사. 위반 목록 반환."""
    bad = []
    bx = []
    for p in seq:
        dx, dy, dz = p["size"]; cx, cy, cz = p["position"]
        bx.append((cx - dx / 2, cx + dx / 2, cy - dy / 2, cy + dy / 2, cz - dz / 2, cz + dz / 2))
    e = 1e-4
    for i, (x0, x1, y0, y1, z0, z1) in enumerate(bx):
        if x0 < -e or y0 < -e or x1 > L + e or y1 > W + e or z1 > H + e:
            bad.append(("bounds", i))
        for j in range(i):
            a0 = bx[j]
            if (min(x1, a0[1]) - max(x0, a0[0]) > e and min(y1, a0[3]) - max(y0, a0[2]) > e
                    and min(z1, a0[5]) - max(z0, a0[4]) > e):
                bad.append(("overlap", i, j))
        if z0 > 0.01:
            area = (x1 - x0) * (y1 - y0); sup = 0.0; com = False
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            for j in range(i):
                a0 = bx[j]
                if abs(a0[5] - z0) < 0.012:
                    ox = min(x1, a0[1]) - max(x0, a0[0]); oy = min(y1, a0[3]) - max(y0, a0[2])
                    if ox > 0 and oy > 0:
                        sup += ox * oy
                        if a0[0] <= cx <= a0[1] and a0[2] <= cy <= a0[3]: com = True
            if sup / area < 0.6 - 1e-3 or not com:
                bad.append(("support", i, round(sup / area, 2)))
    return bad

rows = []
for sd in range(a.seeds):
    boxes = gen(sd)
    p = alg.Palletizer(alg.PalletConfig(length=L, width=W, height=H),
                       alg.AlgorithmConfig(allow_rotation=True, buffer_size=a.buffer))
    t = time.time(); res = p.run(boxes); dt = time.time() - t
    seq = res["sequence"]; SEQS[sd] = seq
    vol = sum(s["size"][0] * s["size"][1] * s["size"][2] for s in seq)
    maxh = max((s["position"][2] + s["size"][2] / 2 for s in seq), default=0)
    bad = check(seq)
    rows.append(dict(seed=sd, util=round(100 * vol / (L * W * H), 2), placed=len(seq), secs=round(dt, 2),
                     maxh=round(maxh, 3), viol=len(bad), mode=getattr(p, "_mode", None)))
    print(rows[-1], flush=True)
u = sorted(r["util"] for r in rows)
summ = dict(seeds=len(rows), util_mean=round(sum(u) / len(u), 2), util_min=u[0], util_median=u[len(u) // 2],
            util_max=u[-1], viol_total=sum(r["viol"] for r in rows), secs_max=max(r["secs"] for r in rows),
            placed_mean=round(sum(r["placed"] for r in rows) / len(rows), 1))
print(json.dumps(summ))
if a.json: json.dump(dict(summary=summ, rows=rows), open(a.json, "w"), indent=1)
if a.dump: json.dump(SEQS, open(a.dump, "w"))
