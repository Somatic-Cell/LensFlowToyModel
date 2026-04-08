from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


PRESETS: Dict[str, str] = {
    "triplet": """# radius thickness eta apertureDiameter
28 4 1.62 24
-32 2.4 1 22
0 1.2 0 14
18 3.2 1.72 18
-14 1.0 1 17
-55 3.0 1.60 20
22 24 1 22
""",
    "patentEx3": """# WO2016069418A1 Example 3 (converted to PBRT-like format)
26.307 1.500 1.786 37.546
12.887 5.395 1.000 24.279
23.013 1.000 1.744 23.635
7.972 6.373 1.000 15.106
-35.634 1.000 1.593 14.825
8.274 8.261 1.000 12.081
24.994 2.451 1.835 13.238
-31.294 0.728 1.000 13.112
10.096 1.991 1.773 10.988
14.004 5.768 1.000 9.803
0 0.100 0 5.439
Infinity 1.021 1.593 5.422
-16.128 0.096 1.000 5.352
16.422 2.710 1.593 5.626
-4.977 0.500 1.847 5.902
-69.615 4.336 1.000 6.475
Infinity 1.744 1.835 10.071
-14.814 0.500 1.000 10.409
Infinity 0.500 1.517 10.630
Infinity 2.999 1.000 10.680
Infinity 0.500 1.517 11.137
Infinity 0.500 1.000 11.187
""",
}


@dataclass
class LensRow:
    radius: float
    thickness: float
    eta: float
    aperture_diameter: float


@dataclass
class LensModel:
    rows: List[LensRow]
    positions: List[float]
    n_left: List[float]
    n_right: List[float]
    sensor_base_x: float
    x_front: float
    x_back: float
    ref_x: float
    stop_index: int
    stop_x: Optional[float]
    stop_radius: Optional[float]
    y_max: float
    back_aperture_radius: float
    min_aperture_radius: float
    A: float
    B: float
    C: float
    D: float
    f: Optional[float]
    d1: Optional[float]
    d2: Optional[float]
    thin_x: Optional[float]
    thin_x_front: Optional[float]
    thin_x_rear: Optional[float]


@dataclass
class ThinModel:
    thin_x: float
    thin_x_front: float
    thin_x_rear: float
    f: float
    stop_x: Optional[float]
    stop_radius: Optional[float]
    thin_stop_x: Optional[float]
    thin_stop_radius: Optional[float]
    sensor_base_x: float
    stop_collapsed_to_thin_plane: bool


@dataclass
class RaySample:
    valid: bool
    alpha_deg: float
    sensor_y: float
    sensor_shift: float
    y_stop: Optional[float]
    theta_stop_deg: Optional[float]
    y_ref: Optional[float]
    theta_deg: Optional[float]
    q: Optional[float]
    p: Optional[float]
    reason: Optional[str] = None


def parse_prescription(text: str) -> List[LensRow]:
    rows: List[LensRow] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "#" in line:
            line = line.split("#", 1)[0].strip()
        parts = [p for p in line.replace(",", " ").replace(";", " ").split() if p]
        if len(parts) < 4:
            raise ValueError(f"Line {line_no}: expected 4 columns")
        r_s, t_s, e_s, a_s = parts[:4]
        radius = math.inf if r_s.lower().startswith("inf") else float(r_s)
        thickness = float(t_s)
        eta = float(e_s)
        aperture_diameter = float(a_s)
        if aperture_diameter <= 0:
            raise ValueError(f"Line {line_no}: apertureDiameter must be > 0")
        rows.append(LensRow(radius, thickness, eta, aperture_diameter))
    if not rows:
        raise ValueError("No valid prescription rows")
    return rows


def mat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a @ b


def build_lens(rows: Sequence[LensRow], ref_offset: float = 15.0) -> LensModel:
    positions: List[float] = []
    x = 0.0
    for row in rows:
        positions.append(x)
        x += row.thickness
    sensor_base_x = x

    n_left: List[float] = []
    n_right: List[float] = []
    current_left = 1.0
    for row in rows:
        n_left.append(current_left)
        nr = current_left if row.eta == 0 else row.eta
        n_right.append(nr)
        current_left = nr

    stop_index = next((i for i, r in enumerate(rows) if r.eta == 0), -1)
    stop_x = positions[stop_index] if stop_index >= 0 else None
    stop_radius = rows[stop_index].aperture_diameter / 2 if stop_index >= 0 else None

    y_max = max(r.aperture_diameter / 2 for r in rows)
    x_front = positions[0]
    x_back = positions[-1]
    ref_x = x_front - ref_offset

    M = np.eye(2)
    for i, row in enumerate(rows):
        nl = n_left[i]
        nr = n_right[i]
        I = np.eye(2)
        if row.eta != 0:
            c = 0.0 if math.isinf(row.radius) else (nl - nr) / (nr * row.radius)
            I = np.array([[1.0, 0.0], [c, nl / nr]], dtype=np.float64)
        M = mat_mul(I, M)
        if i < len(rows) - 1:
            P = np.array([[1.0, row.thickness], [0.0, 1.0]], dtype=np.float64)
            M = mat_mul(P, M)
    A, B = float(M[0, 0]), float(M[0, 1])
    C, D = float(M[1, 0]), float(M[1, 1])

    f = d1 = d2 = thin_x = thin_x_front = thin_x_rear = None
    if abs(C) > 1e-9:
        f = -1.0 / C
        d1 = f * (1.0 - D)
        d2 = f * (1.0 - A)
        thin_x_front = x_front + d1
        thin_x_rear = x_back - d2
        thin_x = thin_x_rear

    return LensModel(
        rows=list(rows),
        positions=positions,
        n_left=n_left,
        n_right=n_right,
        sensor_base_x=sensor_base_x,
        x_front=x_front,
        x_back=x_back,
        ref_x=ref_x,
        stop_index=stop_index,
        stop_x=stop_x,
        stop_radius=stop_radius,
        y_max=y_max,
        back_aperture_radius=rows[-1].aperture_diameter / 2,
        min_aperture_radius=min(r.aperture_diameter / 2 for r in rows),
        A=A,
        B=B,
        C=C,
        D=D,
        f=f,
        d1=d1,
        d2=d2,
        thin_x=thin_x,
        thin_x_front=thin_x_front,
        thin_x_rear=thin_x_rear,
    )


def normalize(vx: float, vy: float) -> Tuple[float, float]:
    l = math.hypot(vx, vy)
    return vx / l, vy / l


def dot(ax: float, ay: float, bx: float, by: float) -> float:
    return ax * bx + ay * by


def refract(dx: float, dy: float, nx: float, ny: float, n1: float, n2: float) -> Optional[Tuple[float, float]]:
    eta = n1 / n2
    cosi = -(dx * nx + dy * ny)
    k = 1.0 - eta * eta * (1.0 - cosi * cosi)
    if k < 0.0:
        return None
    sx = eta * dx + (eta * cosi - math.sqrt(k)) * nx
    sy = eta * dy + (eta * cosi - math.sqrt(k)) * ny
    return normalize(sx, sy)


def intersect_plane(ox: float, oy: float, dx: float, dy: float, x_plane: float) -> Optional[Tuple[float, float, float]]:
    if abs(dx) < 1e-12:
        return None
    t = (x_plane - ox) / dx
    if not (t > 1e-8):
        return None
    return t, x_plane, oy + t * dy


def intersect_sphere_surface(ox: float, oy: float, dx: float, dy: float, x_vertex: float, radius: float) -> Optional[Tuple[float, float, float, float, float]]:
    xc = x_vertex + radius
    yc = 0.0
    R = abs(radius)
    rox = ox - xc
    roy = oy - yc
    A = dx * dx + dy * dy
    B = 2.0 * (rox * dx + roy * dy)
    C = rox * rox + roy * roy - R * R
    disc = B * B - 4.0 * A * C
    if disc < 0.0:
        return None
    s = math.sqrt(disc)
    ts = sorted(t for t in [(-B - s) / (2.0 * A), (-B + s) / (2.0 * A)] if t > 1e-8)
    if not ts:
        return None
    t = ts[0]
    px = ox + t * dx
    py = oy + t * dy
    nx, ny = normalize(px - xc, py - yc)
    if dot(dx, dy, nx, ny) > 0.0:
        nx, ny = -nx, -ny
    return t, px, py, nx, ny


def build_thin_model_for_condition(lens: LensModel, sensor_shift: float) -> ThinModel:
    if lens.f is None or lens.thin_x_front is None or lens.thin_x_rear is None:
        raise ValueError("Thin model unavailable")
    between_principals = (
        lens.stop_x is not None
        and lens.thin_x_front is not None
        and lens.thin_x_rear is not None
        and min(lens.thin_x_front, lens.thin_x_rear) <= lens.stop_x <= max(lens.thin_x_front, lens.thin_x_rear)
    )
    thin_stop_x = lens.thin_x_rear if between_principals else lens.stop_x
    return ThinModel(
        thin_x=lens.thin_x_rear,
        thin_x_front=lens.thin_x_front,
        thin_x_rear=lens.thin_x_rear,
        f=lens.f,
        stop_x=lens.stop_x,
        stop_radius=lens.stop_radius,
        thin_stop_x=thin_stop_x,
        thin_stop_radius=lens.stop_radius,
        sensor_base_x=lens.sensor_base_x,
        stop_collapsed_to_thin_plane=between_principals,
    )


def group_thin_events(model: ThinModel) -> List[Tuple[float, bool, Optional[float], bool]]:
    stop_x = model.thin_stop_x if model.thin_stop_x is not None else model.stop_x
    stop_radius = model.thin_stop_radius if model.thin_stop_radius is not None else model.stop_radius
    grouped: Dict[float, Dict[str, object]] = {}

    def ensure_event(x: float) -> Dict[str, object]:
        key = round(x, 9)
        if key not in grouped:
            grouped[key] = {"x": x, "has_stop": False, "stop_radius": None, "has_thin_rear": False}
        return grouped[key]

    if stop_x is not None:
        ev = ensure_event(stop_x)
        ev["has_stop"] = True
        ev["stop_radius"] = stop_radius
    ev = ensure_event(model.thin_x_rear)
    ev["has_thin_rear"] = True
    events = sorted(grouped.values(), key=lambda e: float(e["x"]), reverse=True)
    return [
        (float(ev["x"]), bool(ev["has_stop"]), None if ev["stop_radius"] is None else float(ev["stop_radius"]), bool(ev["has_thin_rear"]))
        for ev in events
    ]


def trace_real_backward(lens: LensModel, sensor_y: float, sensor_shift: float, alpha_deg: float) -> RaySample:
    sensor_x = lens.sensor_base_x + sensor_shift
    ox, oy = sensor_x, sensor_y
    dx, dy = normalize(-math.cos(math.radians(alpha_deg)), math.sin(math.radians(alpha_deg)))
    y_stop = theta_stop_deg = None

    for i in range(len(lens.rows) - 1, -1, -1):
        row = lens.rows[i]
        x = lens.positions[i]
        hit = None
        nx = ny = None
        if row.eta == 0 or math.isinf(row.radius):
            plane = intersect_plane(ox, oy, dx, dy, x)
            if plane is None:
                return RaySample(False, alpha_deg, sensor_y, sensor_shift, None, None, None, None, None, None, "plane miss")
            _, px, py = plane
            hit = (px, py)
            if row.eta != 0:
                nx, ny = (1.0, 0.0)
                if dot(dx, dy, nx, ny) > 0.0:
                    nx, ny = -1.0, 0.0
        else:
            sphere = intersect_sphere_surface(ox, oy, dx, dy, x, row.radius)
            if sphere is None:
                return RaySample(False, alpha_deg, sensor_y, sensor_shift, None, None, None, None, None, None, "surface miss")
            _, px, py, nx, ny = sphere
            hit = (px, py)
        px, py = hit
        apr = row.aperture_diameter / 2.0
        if abs(py) > apr + 1e-8:
            return RaySample(False, alpha_deg, sensor_y, sensor_shift, None, None, None, None, None, None, "aperture clip")
        if row.eta == 0:
            y_stop = py
            theta_stop_deg = math.degrees(math.atan2(dy, -dx))
            ox, oy = px, py
            continue
        n1 = lens.n_right[i]
        n2 = lens.n_left[i]
        if abs(n1 - n2) > 1e-12:
            refr = refract(dx, dy, nx, ny, n1, n2)
            if refr is None:
                return RaySample(False, alpha_deg, sensor_y, sensor_shift, None, None, None, None, None, None, "TIR")
            dx, dy = refr
        ox, oy = px, py

    ref_hit = intersect_plane(ox, oy, dx, dy, lens.ref_x)
    if ref_hit is None:
        return RaySample(False, alpha_deg, sensor_y, sensor_shift, y_stop, theta_stop_deg, None, None, None, None, "ref miss")
    _, px, py = ref_hit
    theta_deg = math.degrees(math.atan2(dy, -dx))
    q = py
    p = math.sin(math.radians(theta_deg))
    return RaySample(True, alpha_deg, sensor_y, sensor_shift, y_stop, theta_stop_deg, py, theta_deg, q, p)


def trace_thin_backward(lens: LensModel, thin_model: ThinModel, sensor_y: float, sensor_shift: float, alpha_deg: float) -> RaySample:
    sensor_x = lens.sensor_base_x + sensor_shift
    x = sensor_x
    y = sensor_y
    u = -math.tan(math.radians(alpha_deg))
    y_stop = theta_stop_deg = None

    for ev_x, has_stop, stop_radius, has_thin_rear in group_thin_events(thin_model):
        if not (ev_x < x - 1e-8):
            continue
        if not (ev_x > lens.ref_x + 1e-8):
            continue
        y2 = y + u * (ev_x - x)
        x, y = ev_x, y2
        if has_stop:
            assert stop_radius is not None
            if abs(y) > stop_radius + 1e-8:
                return RaySample(False, alpha_deg, sensor_y, sensor_shift, None, None, None, None, None, None, "stop clip")
            if theta_stop_deg is None:
                theta_stop_deg = -math.degrees(math.atan(u))
            y_stop = y
        if has_thin_rear:
            u = u + y / thin_model.f
            x = thin_model.thin_x_front

    y_ref = y + u * (lens.ref_x - x)
    theta_deg = -math.degrees(math.atan(u))
    q = y_ref
    p = math.sin(math.radians(theta_deg))
    return RaySample(True, alpha_deg, sensor_y, sensor_shift, y_stop, theta_stop_deg, y_ref, theta_deg, q, p)


def sample_common_valid_dataset(
    preset: str = "triplet",
    sensor_y_values: Sequence[float] = (0.0,),
    sensor_shift: float = 0.0,
    ref_offset: float = 15.0,
    angle_range_deg: float = 18.0,
    n_alpha: int = 801,
) -> Dict[str, object]:
    rows = parse_prescription(PRESETS[preset])
    lens = build_lens(rows, ref_offset=ref_offset)
    thin_model = build_thin_model_for_condition(lens, sensor_shift)

    all_real: List[RaySample] = []
    all_thin: List[RaySample] = []
    paired: List[Tuple[RaySample, RaySample]] = []
    context_ids: List[int] = []
    alphas = np.linspace(-angle_range_deg, angle_range_deg, n_alpha)

    for ctx_idx, sensor_y in enumerate(sensor_y_values):
        for alpha in alphas.tolist():
            r = trace_real_backward(lens, sensor_y, sensor_shift, alpha)
            t = trace_thin_backward(lens, thin_model, sensor_y, sensor_shift, alpha)
            if r.valid and t.valid and r.q is not None and t.q is not None and r.p is not None and t.p is not None:
                paired.append((t, r))
                all_real.append(r)
                all_thin.append(t)
                context_ids.append(ctx_idx)

    return {
        "preset": preset,
        "lens": lens,
        "thin_model": thin_model,
        "sensor_y_values": np.asarray(sensor_y_values, dtype=np.float64),
        "sensor_shift": sensor_shift,
        "paired": paired,
        "real": all_real,
        "thin": all_thin,
        "context_ids": np.asarray(context_ids, dtype=np.int64),
    }


def build_chart_tables(dataset: Dict[str, object]) -> Dict[int, Dict[str, np.ndarray]]:
    sensor_y_values = dataset["sensor_y_values"]
    paired = dataset["paired"]
    context_ids = dataset["context_ids"]
    tables: Dict[int, Dict[str, np.ndarray]] = {}
    per_ctx_q: Dict[int, List[float]] = {i: [] for i in range(len(sensor_y_values))}
    per_ctx_p: Dict[int, List[float]] = {i: [] for i in range(len(sensor_y_values))}
    for (t, _r), ctx in zip(paired, context_ids.tolist()):
        assert t.q is not None and t.p is not None
        per_ctx_q[ctx].append(float(t.q))
        per_ctx_p[ctx].append(float(t.p))
    for ctx, q_list in per_ctx_q.items():
        if len(q_list) < 4:
            continue
        q = np.asarray(q_list, dtype=np.float64)
        p = np.asarray(per_ctx_p[ctx], dtype=np.float64)
        order = np.argsort(q)
        q = q[order]
        p = p[order]
        uniq_q, uniq_idx = np.unique(q, return_index=True)
        uniq_p = p[uniq_idx]
        slopes = np.gradient(uniq_p, uniq_q)
        tables[ctx] = {
            "q": uniq_q,
            "p": uniq_p,
            "dp": slopes,
            "q_min": np.asarray([uniq_q[0]], dtype=np.float64),
            "q_max": np.asarray([uniq_q[-1]], dtype=np.float64),
        }
    return tables
