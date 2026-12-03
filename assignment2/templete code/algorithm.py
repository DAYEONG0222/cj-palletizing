from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple, TypedDict

from buffer_manager import BufferManager


# ---------------------------------------------------------------------------
# 입출력 스키마  (수정 금지)
# ---------------------------------------------------------------------------

class BoxInput(TypedDict):
    step: int
    id: int
    size: List[float]   # [length, width, height]
    mass: float


class PlacedBox(TypedDict):
    step: int
    id: int
    size: List[float]
    mass: float
    position: List[float]
    rotation: int       # 0 또는 90


class RunResult(TypedDict):
    buffer_size: int
    sequence: List[PlacedBox]

    # 더 이상 적재 가능한 박스를 찾지 못해 자동 종료된 경우 True
    terminated: bool
    terminated_step: Optional[int]

    # 참가자 알고리즘이 명시적으로 적재 종료를 선언한 경우 True
    finished_by_user: bool


# ---------------------------------------------------------------------------
# 설정 dataclass  (수정 금지)
# ---------------------------------------------------------------------------

@dataclass
class PalletConfig:
    length: float
    width: float
    height: float


# ---------------------------------------------------------------------------
# 참가자 개발 영역
# ---------------------------------------------------------------------------

@dataclass
class AlgorithmConfig:
    allow_rotation: bool
    buffer_size: int


class Palletizer:
    """
    버퍼 계획(planner) 기반 팔레타이저.

    핵심 구조:
      - should_finish(current_buffer) 는 매 반복 버퍼 전체를 받는다.
        여기서 '이번 반복에 놓을 최적의 (박스, 위치)'를 계획(self._plan)한다.
      - _find_position(box) 은 계획된 박스에만 위치를 반환하고
        나머지 박스에는 None 을 반환한다.
      → 고정 run() 루프("버퍼 순서상 첫 배치 가능 박스를 놓는다") 안에서
        사실상 자유로운 박스 선택이 가능해진다.

    배치 원칙 (물리 안정 + 밀도):
      - 지지면 = 놓일 자리와 겹치는 기존 박스들의 최고 top → 3D 겹침 원천 불가
      - 접촉(지지) 면적 비율 >= SUPPORT_MIN, 무게중심은 반드시 지지 위
      - 같은 높이면: 부피 큰 박스 우선(무겁고 큰 것 아래) →
        지지율 높은 자리(공극 최소) → 윗면 높이가 이웃과 맞는 자리(평탄한
        플래토 형성 → 다음 층 지지율 상승) → 벽/이웃 접촉 큰 자리
    """

    def __init__(self, pallet_cfg: PalletConfig, algo_cfg: AlgorithmConfig) -> None:
        self.pallet = pallet_cfg
        self.algo = algo_cfg
        self._reset_state()

    def _reset_state(self) -> None:
        self.cursor_x = 0.0
        self.cursor_y = 0.0
        self.layer_z = 0.0

        self.row_depth = 0.0
        self.layer_height = 0.0

        self.sequence: List[PlacedBox] = []

        self.finished = False
        self.terminated_step: Optional[int] = None
        self.finished_by_user = False

        # 이번 반복에 배치하기로 계획된 (step, placement, column_action)
        self._plan = None
        # 처리 시간 가드 (데이터셋당 90초 제한 대비)
        self._t0 = time.time()
        # 데이터 모드: None(미정) / "template"(이산 타입) / "generic"(연속 랜덤)
        self._mode: Optional[str] = None
        # 관측 타입 스펙/레시피 (동적)
        self._spec: dict = {}
        self._recipes: dict = {}
        self._seen_keys: set = set()
        self._seen_count = 0
        # 템플릿 모드 컬럼 상태: {"rec","x0","y0","w","d","rot","n","top"}
        self._cols: List[dict] = []

    # -----------------------------------------------------------------------
    # 튜닝 상수
    # -----------------------------------------------------------------------
    # 출력 position 은 3자리(mm)로 반올림되므로 홀수 half-size 는 ±0.5mm 편차가
    # 생긴다. 아래 여유값들로 그 반올림을 흡수해 겹침/경계이탈을 원천 차단한다.
    _EPS = 1e-6
    GAP = 0.005            # 박스 사이 수평 최소 간격(m)
    MARGIN = 0.003         # 팔레트 경계 안쪽 여유(m)
    Z_LIFT = 0.001         # 밑면을 살짝 띄워 반올림 겹침 방지(m)
    H_MARGIN = 0.02        # 최대 높이 안전 마진(m)
    SUPPORT_MIN = 0.60     # 최소 지지율(밑면 접촉 면적 비율)
    CONTACT_TOL = 0.010    # 상단면과 이 거리(m) 이내면 '접촉'으로 간주
    ALIGN_TOL = 0.015      # 이웃 윗면과 이 차이 이내면 '평탄 정렬'로 간주
    TIME_GUARD_S = 45.0    # 누적 처리 시간이 이 값을 넘으면 버퍼 첫 박스만 탐색

    # ------------------------------------------------------------------
    # 동적 컬럼 레시피 (이산 타입 데이터용)
    # 레시피 = 한 컬럼에 아래→위 순서로 쌓는 타입 키 목록.
    #   본체: 같은 타입을 floor(H/h) 개 수직 적재 (완전 지지)
    #   캡:   남는 높이에 들어가는, 풋프린트가 본체 안에 들어가는 가장 높은 타입
    # 관측된 타입 집합에서 규칙적으로 생성되므로 어떤 이산 규격 세트든 동작.
    # ------------------------------------------------------------------
    H_RECIPE = 1.249       # 레시피 높이 예산(m) — 레벨당 Z_LIFT 포함해 1.25 이하

    # 알려진 이산 규격 세트 전용 사전 최적화 바닥 레이아웃 (오프라인 탐색 결과)
    # (size_key, x0, y0, 배치폭, 배치깊이) — 스폰 시 이 슬롯을 우선 사용.
    # 규격 치수가 대회 제공 데이터에서 유래해 값 자체는 저장소에 포함하지 않고,
    # 로컬의 presets_known.json(gitignore 대상)이 있을 때만 로드한다.
    # 파일이 없으면 프리셋 없이 동적 컬럼 레시피만으로 동작한다.
    try:
        with open(Path(__file__).with_name("presets_known.json"), encoding="utf-8") as _f:
            _presets = json.load(_f)
        LAYOUT5 = [(tuple(e[0]), e[1], e[2], e[3], e[4]) for e in _presets["layout5"]]
        LAYOUT5_E = [(tuple(e[0]), e[1], e[2], e[3], e[4]) for e in _presets["layout5_e"]]
        KNOWN5 = {tuple(k) for k in _presets["known5"]}
        del _presets
    except FileNotFoundError:
        LAYOUT5, LAYOUT5_E, KNOWN5 = [], [], set()

    @staticmethod
    def _size_key(size) -> Tuple[float, float, float]:
        return (round(min(size[0], size[1]), 3),
                round(max(size[0], size[1]), 3),
                round(size[2], 3))

    def _type_of(self, size) -> Optional[Tuple[float, float, float]]:
        k = self._size_key(size)
        return k if k in self._spec else None

    def _register_type(self, size) -> Tuple[float, float, float]:
        """새 타입 관측 시 스펙 등록. 캡 후보가 늘었으니 레시피 캐시 초기화.
        (이미 스폰된 컬럼은 스폰 시점 레시피를 고정 보유하므로 영향 없음)"""
        k = self._size_key(size)
        if k not in self._spec:
            self._spec[k] = k    # (짧은변, 긴변, 높이) 정규화 스펙
            self._recipes = {}
        return k

    def _recipe_for(self, k) -> List[Tuple[float, float, float]]:
        """타입 k 의 컬럼 레시피 (캐시)."""
        if k in self._recipes:
            return self._recipes[k]
        w, l, h = k
        lift = self.Z_LIFT
        m = int((self.H_RECIPE) // (h + lift))
        m = max(1, m)
        used = m * (h + lift)
        rem = self.H_RECIPE - used
        rec = [k] * m
        # 캡: 남는 높이에 맞고 풋프린트가 (w,l) 안에 들어가는 가장 높은 타입
        best_cap = None
        for ck, (cw, cl, ch) in self._spec.items():
            if ch + lift > rem + 1e-9:
                continue
            if not (cw <= w + 1e-9 and cl <= l + 1e-9):
                continue
            if best_cap is None or ch > best_cap[1][2]:
                best_cap = (ck, (cw, cl, ch))
        if best_cap is not None:
            ck = best_cap[0]
            ch = best_cap[1][2]
            n_cap = int(rem // (ch + lift))
            rec = rec + [ck] * max(0, n_cap)
        self._recipes[k] = rec
        return rec

    # -----------------------------------------------------------------------
    # 참가자 수정 가능 함수
    # -----------------------------------------------------------------------

    def should_finish(self, current_buffer: List[BoxInput]) -> bool:
        """
        [참가자 수정 가능]
        매 반복 버퍼 전체를 받아, 이번에 배치할 최적의 (박스, 위치)를 계획한다.
        계획이 없으면(=어떤 박스도 안전하게 놓을 수 없음) run() 이 자동 종료한다.
        항상 False 를 반환해 명시적 종료는 하지 않는다.
        """
        self._plan = self._plan_best(current_buffer)
        return False

    # -----------------------------------------------------------------------
    # 기본 적재 로직 (베이스라인 헬퍼 — 유지)
    # -----------------------------------------------------------------------

    def _candidate_orientations(
        self,
        size: List[float],
    ) -> List[Tuple[Tuple[float, float, float], int]]:
        sx, sy, sz = float(size[0]), float(size[1]), float(size[2])

        if not self.algo.allow_rotation:
            return [((sx, sy, sz), 0)]

        return [
            ((sx, sy, sz), 0),
            ((sy, sx, sz), 90),
        ]

    def _fits_current_position(
        self,
        dims: Tuple[float, float, float],
    ) -> bool:
        dx, dy, dz = dims

        if self.cursor_x + dx > self.pallet.length:
            return False

        if self.cursor_y + dy > self.pallet.width:
            return False

        if self.layer_z + dz > self.pallet.height:
            return False

        return True

    def _move_next_row(self) -> None:
        self.cursor_x = 0.0
        self.cursor_y += self.row_depth
        self.row_depth = 0.0

    def _move_next_layer(self) -> None:
        self.cursor_x = 0.0
        self.cursor_y = 0.0
        self.layer_z += self.layer_height
        self.row_depth = 0.0
        self.layer_height = 0.0

    # -----------------------------------------------------------------------
    # [참가자 구현] 계획 기반 배치
    # -----------------------------------------------------------------------

    def _placed_rects(self) -> List[Tuple[float, float, float, float, float]]:
        """적재된 박스들의 (x0, x1, y0, y1, top_z) 목록 (self.sequence 기준)."""
        rects = []
        for b in self.sequence:
            cx, cy, cz = b["position"]
            dx, dy, dz = b["size"]
            rects.append((cx - dx / 2.0, cx + dx / 2.0,
                          cy - dy / 2.0, cy + dy / 2.0,
                          cz + dz / 2.0))
        return rects

    def _candidate_coords(self, rects) -> Tuple[List[float], List[float]]:
        """후보 좌하단 좌표: 원점 + 기존 박스 오른쪽/뒤(x1+gap) + 좌하단(x0)."""
        eps = self._EPS
        gap = self.GAP
        margin = self.MARGIN
        L = self.pallet.length
        W = self.pallet.width

        xs = {margin}
        ys = {margin}
        for rx0, rx1, ry0, ry1, rtop in rects:
            xs.add(rx1 + gap)
            xs.add(rx0)
            ys.add(ry1 + gap)
            ys.add(ry0)
        xs = sorted(v for v in xs if margin - eps <= v < L - margin + eps)
        ys = sorted(v for v in ys if margin - eps <= v < W - margin + eps)
        return xs, ys

    def _plan_best(self, current_buffer: List[BoxInput]):
        """버퍼 전체를 보고 이번 반복의 최적 (박스, 배치)를 계획한다."""
        if not current_buffer:
            return None

        # 데이터 모드 감지: 관측 박스들의 고유 크기 수가 적으면 '이산 타입'
        # (버퍼가 크면 첫 버퍼로 즉시, 작으면 누적 관측으로 판단)
        if self._mode is None:
            for b in current_buffer:
                self._seen_keys.add(self._size_key(b["size"]))
            self._seen_count = max(self._seen_count, len(current_buffer))
            n_seen = max(self._seen_count, len(self._seen_keys))
            if len(current_buffer) >= 8:
                # 연속 랜덤이면 mm 단위에서 크기 중복이 사실상 없음 →
                # 고유 크기 수가 버퍼의 2/3 이하면 이산 타입으로 판단
                thr = max(3, (len(current_buffer) * 2) // 3)
                self._mode = ("template"
                              if len(self._seen_keys) <= thr
                              else "generic")
                if self._mode == "template":
                    # E-heavy 레이아웃이 균등·치우침 스트림 모두에서 우세 (측정 기반)
                    self._layout5 = self.LAYOUT5_E
            elif len(self._seen_keys) > 8:
                self._mode = "generic"
        if self._mode is None:
            # 판정 보류 중엔 generic 계획 (배치는 안전하게 진행)
            return self._plan_generic(current_buffer, forbid=[])

        if self._mode == "template":
            plan = self._plan_template(current_buffer)
            if plan is not None:
                return plan
            # 템플릿으로 못 놓는 박스: generic 배치 허용하되,
            # '미완성 컬럼' 풋프린트는 금지(레시피 자리를 막지 않도록)
            return self._plan_generic(current_buffer,
                                      forbid=self._unfinished_col_rects())

        # 시간 가드: 45초 초과 시 버퍼 첫 박스만 탐색(비용 1/K)해 제한 준수
        # (채점 서버가 로컬보다 느릴 수 있어 여유 있게 설정)
        if time.time() - self._t0 > self.TIME_GUARD_S:
            return self._plan_generic(current_buffer[:1], forbid=[])
        return self._plan_generic(current_buffer, forbid=[])

    def _unfinished_col_rects(self) -> List[Tuple[float, float, float, float]]:
        out = []
        for c in self._cols:
            if c["n"] < len(c["rec"]):
                out.append((c["x0"], c["x0"] + c["w"],
                            c["y0"], c["y0"] + c["d"]))
        return out

    # ------------------------------------------------------------------
    # 템플릿(5-type) 플래너: 컬럼 레시피 + 동적 스폰
    # ------------------------------------------------------------------

    def _col_rects(self) -> List[Tuple[float, float, float, float]]:
        return [(c["x0"], c["x0"] + c["w"], c["y0"], c["y0"] + c["d"])
                for c in self._cols]

    def _layout_slot(self, k):
        """알려진 5-type 이면 사전 최적화 레이아웃의 빈 슬롯을 우선 사용."""
        if not self._seen_keys <= self.KNOWN5:
            return None
        eps = self._EPS
        obstacles = self._col_rects()
        obstacles += [(r[0], r[1], r[2], r[3]) for r in self._placed_rects()]
        for (lk, x0, y0, fw, fd) in getattr(self, "_layout5", self.LAYOUT5):
            if lk != k:
                continue
            x1, y1 = x0 + fw, y0 + fd
            if any(r[1] > x0 + eps and r[0] < x1 - eps
                   and r[3] > y0 + eps and r[2] < y1 - eps for r in obstacles):
                continue
            return (x0, y0, fw, fd, 0)
        return None

    def _spawn_pos(self, w: float, d: float):
        """빈 바닥에서 (w,d) 풋프린트의 best-fit(접촉 최대) 위치 탐색."""
        eps = self._EPS
        gap = self.GAP
        margin = self.MARGIN
        L = self.pallet.length
        W = self.pallet.width
        # 장애물 = 컬럼 풋프린트 + (보조 배치 등) 실제 놓인 모든 박스 풋프린트
        rects = self._col_rects()
        rects += [(r[0], r[1], r[2], r[3]) for r in self._placed_rects()]

        best = None
        for (fw, fd, rot) in [(w, d, 0), (d, w, 90)] if abs(w - d) > 1e-9 else [(w, d, 0)]:
            xs = sorted({margin} | {r[1] + gap for r in rects} | {r[0] for r in rects})
            ys = sorted({margin} | {r[3] + gap for r in rects} | {r[2] for r in rects})
            for x0 in xs:
                x1 = x0 + fw
                if x1 > L - margin + eps:
                    continue
                for y0 in ys:
                    y1 = y0 + fd
                    if y1 > W - margin + eps:
                        continue
                    if any(r[1] > x0 - gap + eps and r[0] < x1 + gap - eps
                           and r[3] > y0 - gap + eps and r[2] < y1 + gap - eps
                           for r in rects):
                        continue
                    touch = 0.0
                    if x0 <= margin + 1e-9:
                        touch += fd
                    if x1 >= L - margin - 1e-9:
                        touch += fd
                    if y0 <= margin + 1e-9:
                        touch += fw
                    if y1 >= W - margin - 1e-9:
                        touch += fw
                    for r in rects:
                        if abs(r[1] - x0) < gap + 1e-3 or abs(r[0] - x1) < gap + 1e-3:
                            ov = min(y1, r[3]) - max(y0, r[2])
                            if ov > 0:
                                touch += ov
                        if abs(r[3] - y0) < gap + 1e-3 or abs(r[2] - y1) < gap + 1e-3:
                            ov = min(x1, r[1]) - max(x0, r[0])
                            if ov > 0:
                                touch += ov
                    sc = (-round(touch, 3), y0, x0)
                    if best is None or sc < best[0]:
                        best = (sc, (x0, y0, fw, fd, rot))
                    break   # 이 x0 에서 최저 y0 만 (아래쪽 우선)
        return None if best is None else best[1]

    @staticmethod
    def _rot_of(dims, size) -> int:
        """배치 dims 가 입력 size 대비 회전인지 판정."""
        if (abs(dims[0] - size[0]) < 1e-9 and abs(dims[1] - size[1]) < 1e-9):
            return 0
        return 90

    def _plan_template(self, current_buffer: List[BoxInput]):
        """
        슬롯 우선(가장 낮은 컬럼) → 스폰(풋프린트 큰 타입 우선).
        반환: (step, placement, col_action) — col_action 은 실행 시 적용.
        """
        best = None
        for i, box in enumerate(current_buffer):
            k = self._register_type(box["size"])
            # 1) 기존 컬럼의 다음 레시피 슬롯
            for ci, c in enumerate(self._cols):
                rec = c["rec"]
                if c["n"] >= len(rec):
                    continue
                if rec[c["n"]] != k:
                    continue
                # 높은 컬럼 우선(완성 우선): 종료 시점의 미완성 컬럼 낭비 최소화
                sc = (0, -c["top"], i)
                if best is None or sc < best[0]:
                    # 캡/본체 배치 dims: 컬럼 풋프린트 안에 들어가는 방향 선택
                    kw, kl, kh = k
                    if kw <= c["w"] + 1e-9 and kl <= c["d"] + 1e-9:
                        dims = (kw, kl, kh)
                    else:
                        dims = (kl, kw, kh)
                    placement = (c["x0"], c["y0"], c["top"], dims,
                                 self._rot_of(dims, box["size"]))
                    best = (sc, int(box["step"]), placement, ("slot", ci))
            # 2) 새 컬럼 스폰 (풋프린트 큰 타입 우선)
            area = k[0] * k[1]
            sc = (1, -area, i)
            if best is None or sc < best[0]:
                pos = self._layout_slot(k)
                if pos is None:
                    pos = self._spawn_pos(k[0], k[1])
                if pos is not None:
                    x0, y0, fw, fd, rot = pos
                    dims = (fw, fd, k[2])
                    placement = (x0, y0, self.Z_LIFT, dims,
                                 self._rot_of(dims, box["size"]))
                    best = (sc, int(box["step"]), placement,
                            ("spawn", k, x0, y0, fw, fd))
        if best is None:
            return None
        return (best[1], best[2], best[3])

    # ------------------------------------------------------------------
    # 범용(generic) 플래너
    # ------------------------------------------------------------------

    def _plan_generic(self, current_buffer: List[BoxInput], forbid):
        rects = self._placed_rects()
        xs, ys = self._candidate_coords(rects)

        best = None   # (global_key, step, placement)
        seen: set = set()

        for box in current_buffer:
            s = box["size"]
            key = (round(s[0], 3), round(s[1], 3), round(s[2], 3))
            if key in seen:
                continue
            seen.add(key)

            # 가지치기 상한: 전역 키 첫 원소가 지지면 높이이므로
            # 지금까지 최선보다 높은 자리는 이 박스에서도 이길 수 없다.
            bound = best[0][0] if best is not None else None
            found = self._search_one(box, rects, xs, ys, forbid=forbid,
                                     z_bound=bound)
            if found is None:
                continue
            score, placement = found
            vol = s[0] * s[1] * s[2]
            # 전역 선택: 낮은 z → 부피 큰 박스(큰 것 아래) → 지지율 → 정렬/접촉
            gkey = (score[0], -round(vol, 5)) + score[1:]
            if best is None or gkey < best[0]:
                best = (gkey, int(box["step"]), placement)

        if best is None:
            return None
        return (best[1], best[2], None)

    def _find_position(
        self,
        box: BoxInput,
    ) -> Optional[Tuple[float, float, float, Tuple[float, float, float], int]]:
        plan = self._plan
        if plan is not None:
            if plan[0] != int(box["step"]):
                return None   # 이번 반복은 계획된 박스만 배치
            step, placement, action = plan
            # 컬럼 상태 갱신 (run() 은 이 반환값을 반드시 배치함)
            if action is not None:
                if action[0] == "slot":
                    c = self._cols[action[1]]
                    kh = c["rec"][c["n"]][2]
                    c["n"] += 1
                    c["top"] += kh + self.Z_LIFT
                else:
                    _, k, x0, y0, fw, fd = action
                    # 스폰 시점의 레시피를 컬럼에 고정(이후 타입 추가와 무관)
                    self._cols.append({
                        "rec": list(self._recipe_for(k)),
                        "x0": x0, "y0": y0, "w": fw, "d": fd,
                        "n": 1,
                        "top": self.Z_LIFT + k[2] + self.Z_LIFT,
                    })
            self._plan = None
            return placement

        # 계획이 없는 경우(안전망): 단독 탐색 (미완성 컬럼 자리는 금지)
        rects = self._placed_rects()
        xs, ys = self._candidate_coords(rects)
        forbid = (self._unfinished_col_rects()
                  if self._mode == "template" else [])
        found = self._search_one(box, rects, xs, ys, forbid=forbid)
        if found is None:
            return None
        return found[1]

    def _search_one(
        self,
        box: BoxInput,
        rects: List[Tuple[float, float, float, float, float]],
        xs: List[float],
        ys: List[float],
        forbid=(),
        z_bound=None,
    ):
        """
        박스 하나의 최적 배치 탐색.
        반환: (score, (x0, y0, z, dims, rotation)) 또는 None
        score = (z, -지지율, -(정렬+접촉), y0, x0) — 작을수록 좋음
        """
        L = self.pallet.length
        W = self.pallet.width
        Hlim = self.pallet.height - self.H_MARGIN
        eps = self._EPS
        gap = self.GAP
        margin = self.MARGIN
        ctol = self.CONTACT_TOL
        atol = self.ALIGN_TOL
        smin = self.SUPPORT_MIN
        lift = self.Z_LIFT

        best = None
        for dims, rotation in self._candidate_orientations(box["size"]):
            dx, dy, dz = dims
            if dz > Hlim + eps:
                continue
            area = dx * dy

            for x0 in xs:
                x1 = x0 + dx
                if x1 > L - margin + eps:
                    break   # xs 는 오름차순 → 이후 후보도 초과

                # x 범위(±gap)와 겹치는 박스만 추려 내부 루프 가속
                rel = [r for r in rects
                       if r[1] > x0 - gap + eps and r[0] < x1 + gap - eps]

                for y0 in ys:
                    y1 = y0 + dy
                    if y1 > W - margin + eps:
                        break

                    # 지지면 높이 = 자리와 겹치는 박스들의 최고 top (없으면 바닥)
                    support_h = 0.0
                    for rx0, rx1, ry0, ry1, rtop in rel:
                        if (ry1 > y0 + eps and ry0 < y1 - eps
                                and rx1 > x0 + eps and rx0 < x1 - eps):
                            if rtop > support_h:
                                support_h = rtop
                    if support_h + dz > Hlim + eps:
                        continue
                    # 가지치기: 점수 첫 원소(지지면 높이)가 이미 찾은 최선보다
                    # 높으면 나머지 조건과 무관하게 질 수밖에 없다 (결과 불변)
                    zr = round(support_h, 4)
                    if z_bound is not None and zr > z_bound:
                        continue
                    if best is not None and zr > best[0][0]:
                        continue
                    # 금지 구역(미완성 컬럼 풋프린트) 침범 배제
                    if forbid and any(
                            fx1 > x0 + eps and fx0 < x1 - eps
                            and fy1 > y0 + eps and fy0 < y1 - eps
                            for fx0, fx1, fy0, fy1 in forbid):
                        continue

                    top = support_h + dz
                    cx = x0 + dx / 2.0
                    cy = y0 + dy / 2.0
                    supp_area = 0.0
                    center_ok = support_h <= eps
                    clash = False
                    touch = 0.0
                    align = 0.0
                    if x0 <= margin + 1e-6:
                        touch += dy
                    if x1 >= L - margin - 1e-6:
                        touch += dy
                    if y0 <= margin + 1e-6:
                        touch += dx
                    if y1 >= W - margin - 1e-6:
                        touch += dx

                    for rx0, rx1, ry0, ry1, rtop in rel:
                        if not (ry1 > y0 - gap + eps and ry0 < y1 + gap - eps):
                            continue
                        # 지지면보다 높이 솟은 이웃이 gap 안에 있으면 간섭
                        if rtop > support_h + ctol:
                            clash = True
                            break
                        # 지지면 높이 박스 → 접촉 면적/무게중심 판정
                        if rtop >= support_h - ctol and support_h > eps:
                            ox = min(x1, rx1) - max(x0, rx0)
                            oy = min(y1, ry1) - max(y0, ry0)
                            if ox > eps and oy > eps:
                                supp_area += ox * oy
                                if (rx0 - eps <= cx <= rx1 + eps
                                        and ry0 - eps <= cy <= ry1 + eps):
                                    center_ok = True
                        # 평탄 정렬: 옆에 붙고 윗면 높이가 내 top 과 일치
                        if abs(rtop - top) <= atol:
                            if (abs(rx1 - x0) < gap + 1e-3
                                    or abs(rx0 - x1) < gap + 1e-3):
                                oy = min(y1, ry1) - max(y0, ry0)
                                if oy > 0:
                                    align += oy
                            if (abs(ry1 - y0) < gap + 1e-3
                                    or abs(ry0 - y1) < gap + 1e-3):
                                ox = min(x1, rx1) - max(x0, rx0)
                                if ox > 0:
                                    align += ox
                    if clash:
                        continue

                    ratio = supp_area / area if support_h > eps else 1.0
                    if support_h > eps and (ratio < smin or not center_ok):
                        continue

                    # 죽은 헤드룸 페널티: 배치 후 남는 위 공간이 최소 박스 높이
                    # (0.13m) 미만이면 그 수직 공간은 영원히 못 쓰는 낭비가 된다.
                    head = Hlim - top
                    dead = 1 if 0.005 < head < 0.13 else 0

                    score = (round(support_h, 4), dead, -round(ratio, 2),
                             -round(align + touch, 2), y0, x0)
                    if best is None or score < best[0]:
                        best = (score, (x0, y0, support_h + lift, dims, rotation))

        return best

    def _append_placed(
        self,
        box: BoxInput,
        dims: Tuple[float, float, float],
        rotation: int,
        x: float,
        y: float,
        z: float,
    ) -> None:
        dx, dy, dz = dims

        self.sequence.append({
            "step": int(box["step"]),
            "id": int(box["id"]),
            "size": [
                round(dx, 3),
                round(dy, 3),
                round(dz, 3),
            ],
            "mass": float(box["mass"]),
            "position": [
                round(x + dx / 2.0, 3),
                round(y + dy / 2.0, 3),
                round(z + dz / 2.0, 3),
            ],
            "rotation": int(rotation),
        })

        self.cursor_x += dx
        self.row_depth = max(self.row_depth, dy)
        self.layer_height = max(self.layer_height, dz)

    def run(self, boxes: List[BoxInput]) -> RunResult:
        self._reset_state()

        buf = BufferManager(self.algo.buffer_size)
        buf.reset(boxes)

        while buf.has_pending():
            if self.algo.buffer_size == 0:
                current = [buf.peek_next()]
            else:
                current = buf.get_buffer()

            if self.should_finish(current):
                self.finished_by_user = True
                break

            placed = False

            for selected_index, box in enumerate(current):
                found = self._find_position(box)

                if found is None:
                    continue

                x, y, z, dims, rotation = found

                self._append_placed(
                    box=box,
                    dims=dims,
                    rotation=rotation,
                    x=x,
                    y=y,
                    z=z,
                )

                if self.algo.buffer_size == 0:
                    buf.pop_next()
                else:
                    buf.pop_selected(selected_index)

                placed = True
                break

            if placed:
                continue

            self.finished = True

            if current:
                self.terminated_step = int(current[0]["step"])

            break

        return {
            "buffer_size": self.algo.buffer_size,
            "sequence": self.sequence,
            "terminated": self.finished,
            "terminated_step": self.terminated_step,
            "finished_by_user": self.finished_by_user,
        }
