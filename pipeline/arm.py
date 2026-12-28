"""Step 2: recover the arm's geometry from NORMAL TRAINING cycles only.

The robot's controller logs `computed_torque`, its own noise-free physics estimate. We fit a standard
rigid-body model (joints 2-3-4 parallel, like most cobots) until it reproduces that signal.
Torque is linear in the masses, so only the link lengths need a search.
"""
import json
import numpy as np
from data import CACHE, RESULTS, load

GRAVITY = 9.81
SIGN = np.array([-1.0, 1, -1, -1, -1, 1])              # joint directions   } the best of 64 layouts tried
OFFSET = np.array([0.0, 0, 0, 0, np.pi, 0])             # joint zero offsets }
D6 = 0.10                                               # flange length: has no effect on torque, so not identifiable
cross = np.cross


def _rot_z(t):
    c, s, z, o = np.cos(t), np.sin(t), np.zeros_like(t), np.ones_like(t)
    return np.stack([np.stack([c, -s, z], -1), np.stack([s, c, z], -1), np.stack([z, z, o], -1)], -2)


def _rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def frames(q, v, a, lengths, sign=SIGN, offset=OFFSET):
    """Position, rotation and motion of each link at every moment (gravity enters as an upward acceleration)."""
    a2, a3, d4, d5 = lengths
    n = len(q); q, v, a = q * sign + offset, v * sign, a * sign
    step = [(0, 0, 0), (a2, 0, 0), (a3, 0, 0), (0, 0, d4), (0, 0, d5), (0, 0, D6)]
    twist = [np.pi / 2, 0, 0, np.pi / 2, -np.pi / 2, 0]
    R = np.broadcast_to(np.eye(3), (n, 3, 3)); p, w, dw, acc = (np.zeros((n, 3)) for _ in range(4)); acc[:, 2] = GRAVITY
    out = []
    for i in range(6):
        z = R[:, :, 2]
        dw = dw + z * a[:, i:i + 1] + cross(w, z * v[:, i:i + 1]); w = w + z * v[:, i:i + 1]
        link = R @ _rot_z(q[:, i]); out.append(dict(R=link, p=p, w=w, dw=dw, acc=acc, axis=z))
        r = link @ np.array(step[i], float)
        acc = acc + cross(dw, r) + cross(w, cross(w, r)); p = p + r; R = link @ _rot_x(twist[i])
    return out


def link_regressor(F, k, sign=SIGN, point_only=False):
    """Torque at all joints per unit of link k's parameters: mass, mass*position (3), and inertia (6)."""
    f_ = F[k]; n = len(f_["p"]); m = 4 if point_only else 10
    force, moment = np.zeros((n, 3, m)), np.zeros((n, 3, m)); force[:, :, 0] = f_["acc"]
    for c in range(3):
        e = f_["R"][:, :, c]
        force[:, :, 1 + c] = cross(f_["dw"], e) + cross(f_["w"], cross(f_["w"], e)); moment[:, :, 1 + c] = cross(e, f_["acc"])
    if not point_only:
        for c, (i, j) in enumerate([(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]):
            ei, ej = f_["R"][:, :, i], f_["R"][:, :, j]
            def inertia(x):
                y = ei * (ej * x).sum(1, keepdims=True)
                return y if i == j else y + ej * (ei * x).sum(1, keepdims=True)
            moment[:, :, 4 + c] = inertia(f_["dw"]) + cross(f_["w"], inertia(f_["w"]))
    Y = np.zeros((n, 6, m))
    for i in range(k + 1):                                # a load on link k is only felt by joints 1..k
        z = F[i]["axis"]
        Y[:, i] = np.einsum("na,nac->nc", z, moment) + np.einsum("na,nac->nc", cross(z, f_["p"] - F[i]["p"]), force)
    return Y * np.asarray(sign)[None, :, None]


def design(q, v, a, lengths, sign=SIGN, offset=OFFSET):
    F = frames(q, v, a, lengths, sign, offset)
    return np.concatenate([link_regressor(F, k, sign) for k in range(6)], 2)


def solve(A, b, keep=1e-9):
    s = np.abs(A).max(0) + 1e-12
    U, S, Vt = np.linalg.svd(A / s, full_matrices=False); k = S > S[0] * keep
    return Vt[k].T @ ((U[:, k].T @ b) / S[k]) / s


def identify():
    from scipy.optimize import least_squares
    file = RESULTS / "arm_geometry.json"
    if file.exists():
        return json.loads(file.read_text())
    signals, row_cycle, cycles = load()
    train = np.flatnonzero(cycles["train"]); rng = np.random.default_rng(0)
    moving = (np.abs(signals["v"]).max(1) > 1e-3); start = np.searchsorted(row_cycle, row_cycle)
    before_grip = np.arange(len(row_cycle)) - start < 550  # the controller may add the can's weight after gripping
    ok = moving & before_grip
    fit_rows = rng.choice(np.flatnonzero(ok & np.isin(row_cycle, train[:700])), 1500, replace=False)
    check_rows = rng.choice(np.flatnonzero(ok & np.isin(row_cycle, train[700:])), 4000, replace=False)
    get = lambda rows: [signals[k][rows].astype(float) for k in ("q", "v", "a", "model")]
    q, v, a, t = get(fit_rows); w = 1 / t.std(0)
    b = (t * w).ravel(); weigh = lambda Y: (Y * w[None, :, None]).reshape(-1, 60)

    def error(L):
        A = weigh(design(q, v, a, L)); return b - A @ solve(A, b)
    best = least_squares(error, [0.45, 0.41, 0.14, 0.14], diff_step=1e-4, xtol=1e-12, ftol=1e-12, max_nfev=25)
    A = weigh(design(q, v, a, best.x)); par = solve(A, b)
    q, v, a, t = get(check_rows)
    err = design(q, v, a, best.x).reshape(-1, 60) @ par - t.ravel(); err = err.reshape(-1, 6)
    out = dict(lengths=best.x.tolist(), names=["upper arm", "forearm", "wrist offset 1", "wrist offset 2"],
               fit_error_percent=float(100 * np.sqrt(np.mean(best.fun ** 2))),
               unseen_rmse_nm=np.sqrt((err ** 2).mean(0)).tolist(), torque_std_nm=t.std(0).tolist())
    file.write_text(json.dumps(out, indent=1)); return out


if __name__ == "__main__":
    print(json.dumps(identify(), indent=1))
