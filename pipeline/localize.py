"""Step 4: name the faulty joint by matching the error pattern to physics.

For every cycle we ask: which joint, with which kind of fault, best explains the prediction errors?
  * extra weight at joint k : loads the joints before it as the arm geometry dictates. The weight sits within a few
                              centimetres of joint k, on either side of it (mass, side and exact position unknown)
  * friction at joint k     : extra torque against the direction of motion, at joint k only
  * motor fault at joint k  : the motor torque of joint k is scaled up or changes in some other smooth way, and it
                              ripples quickly. Nothing changes in the torque sensors
Each cycle's errors are first summarised as a short vector ("fingerprint"). Normal training cycles tell us how
fingerprints vary by chance; the best explanation is the one with the highest Gaussian likelihood.
No faulty cycle is used to fit anything, but two modelling choices were made after looking at faulty cycles: a weight
may sit on both sides of a joint, and what a motor fault looks like. versions() returns every version of the motor
model that was compared, so that summary.held_out() can choose one without seeing the fault it is scored on.

Tried and rejected: letting the zero of every sensor move freely, to absorb drift. It helped friction and hurt weight.
"""
import numpy as np
from scipy.stats import norm
from sklearn.covariance import ledoit_wolf
from arm import OFFSET, SIGN, frames, identify, link_regressor
from data import load
from model import predictions

MASSES = (0.1, 0.2, 0.4, 0.8)      # kg, equally likely
SPREAD = 0.08                      # m, how far from the joint centre a weight may sit
FRICTION = 0.3                     # typical extra friction, as a share of the joint's usual motor torque
MOTOR_GAIN = 0.3                   # typical relative change of the motor torque
RIPPLE = 5.0                       # typical growth of the motor's fast ripple, in training standard deviations
STRIDE = 2                         # use every 2nd time step
KINDS = ["weight", "friction", "motor"]


def fingerprints(run, share=1.0, seed=0):
    signals, row_cycle, cycles = load(); pred, used = predictions(run, share, seed)
    signals = dict(signals, torque=np.c_[signals["sensor"], signals["motor"]])
    return summarise(signals, row_cycle, len(cycles), pred, used, np.r_[used, np.flatnonzero(~cycles["train"])], identify()["lengths"])


def summarise(signals, row_cycle, n, pred, used, wanted, lengths, sign=SIGN, gain=None, masses=MASSES):
    """Fingerprints of the wanted cycles. signals["torque"] holds 6 or 12 columns; the last 6 are always the motors.
    lengths: the arm's dimensions, or None if unknown (then there is no weight explanation)."""
    keep = np.isin(row_cycle, wanted) & (np.arange(len(row_cycle)) % STRIDE == 0)
    cyc = row_cycle[keep]; s = {k: x[keep].astype(float) for k, x in signals.items()}; full_pred = pred; pred = pred[keep].astype(float)
    fit = np.isin(cyc, used); C = pred.shape[1]; M = C - 6        # number of torque signals; where the motors start
    error = s["torque"] - pred
    count = np.maximum(np.bincount(cyc, minlength=n), 1)
    per_cycle = lambda x: np.bincount(cyc, x, minlength=n) / count
    q, v, a = s["q"], s["v"], s["a"]; sgn = np.tanh(v / 0.02); elbow = q[:, 1] + sign[1] * sign[2] * q[:, 2]
    # basis functions: gravity shapes, accelerations, motion direction, load
    common = [np.cos(q[:, 1]), np.sin(q[:, 1]), np.cos(elbow), np.sin(elbow), a[:, 0], a[:, 1], a[:, 2]]
    basis = []
    for c in range(C):
        j = c % 6
        B = np.stack(common + [v[:, j], sgn[:, j], a[:, j], pred[:, M + j]], 1)
        mean, cov = B[fit].mean(0), np.cov(B[fit].T); val, vec = np.linalg.eigh(cov / np.sqrt(np.outer(np.diag(cov), np.diag(cov))))
        good = val > 1e-6
        basis.append(np.c_[np.ones(len(B)), ((B - mean) / np.sqrt(np.diag(cov))) @ (vec[:, good] / np.sqrt(val[good]))])
    unit = error[fit].std(0)
    size = [b.shape[1] for b in basis]; at = np.r_[0, np.cumsum(size)]; D = at[-1]
    def project(col, x):                                # x: rows -> cycles x basis size
        return np.stack([per_cycle(basis[col][:, b] * x) for b in range(size[col])], 1) / unit[col]
    E = np.concatenate([project(c, error[:, c]) for c in range(C)], 1)

    # how strongly each sensor reacts to a real load (slope against the controller's physics signal)
    if gain is None:
        gain = np.zeros(C)
        for c in range(C):
            j = c % 6; X = np.c_[s["model"][:, j], sgn[:, j], v[:, j], a[:, j], np.ones(len(v))][fit]
            gain[c] = np.linalg.lstsq(X / X.std(0).clip(1e-9), s["torque"][fit, c], rcond=None)[0][0] / X[:, 0].std().clip(1e-9) if j < 5 else 1.0
    if lengths: F = frames(q, v, a, lengths, sign, OFFSET if sign is SIGN else np.zeros(6))
    weight = np.zeros((n, 6, D, 4)); friction = np.zeros((n, 6, D, C // 3)); motor = np.zeros((n, 6, D, 1))
    for k in range(6):
        if lengths: Y = link_regressor(F, k, sign, point_only=True)
        for c in range(C if lengths else 0):
            j = c % 6
            if j <= k:
                for m in range(4): weight[:, k, at[c]:at[c + 1], m] = gain[c] * project(c, Y[:, j, m])
        level = s["motor"][fit, k].std(); vmax = np.abs(v[:, k]).max()
        for i, c in enumerate(range(k, C, 6)):
            friction[:, k, at[c]:at[c + 1], 2 * i] = project(c, sgn[:, k] * level)
            friction[:, k, at[c]:at[c + 1], 2 * i + 1] = project(c, v[:, k] / vmax * level)
        motor[:, k, at[M + k]:at[M + 1 + k], 0] = project(M + k, pred[:, M + k])
    mae = np.stack([per_cycle(np.abs(error[:, c])) for c in range(C)], 1)
    # fast ripple: how much each signal's error jumps from one time step to the next
    full = signals["torque"].astype(float) - full_pred; rows = np.bincount(row_cycle); start = np.r_[0, np.cumsum(rows)[:-1]]
    jump = np.diff(full, axis=0, prepend=full[:1]); jump[start] = 0
    ripple = np.log(np.sqrt(np.add.reduceat(jump ** 2, start) / rows[:, None]))
    return dict(sizes=size, E=E, weight=weight, friction=friction, motor=motor, mae=mae, used=used, gain=gain, ripple=ripple, lengths=lengths, masses=masses,
                motor_part=[np.arange(at[M + k], at[M + 1 + k]) for k in range(6)])


def usual_errors(f):
    """Mean and spread of normal fingerprints. The robot drifts slowly over time, so the spread is widened by how much
    later training cycles exceed what earlier ones predict (training cycles only)."""
    base = f["E"][np.sort(f["used"])]; half = len(base) // 2
    early, late = base[:half], base[half:]; m = early.mean(0); c, _ = ledoit_wolf(early - m)
    size = lambda x, mean, P: np.einsum("ij,jk,ik->i", x - mean, P, x - mean).mean()
    drift = max(1.0, size(late, m, np.linalg.inv(c)) / size(early, m, np.linalg.inv(c)))
    mu = base.mean(0); cov, _ = ledoit_wolf(base - mu)
    return mu, cov * drift, drift


def explain(f, which):
    """Log-likelihood of every (kind, joint) explanation: cycles x 3 x 6, plus the 'no fault' value."""
    mu, cov, _ = usual_errors(f); a2, a3, d4, d5 = f["lengths"] or np.zeros(4)
    # centre of joint k, seen from the link before it
    end = {1: (0, 0, 0), 2: (a2, 0, 0), 3: (a3, 0, 0), 4: (0, 0, d4), 5: (0, 0, d5)}
    P = np.linalg.inv(cov); size = f["friction"].shape[-1]; out = np.zeros((len(which), 3, 6)); null = np.zeros(len(which))
    for r, c in enumerate(which):
        e = f["E"][c] - mu; Pe = P @ e; null[r] = -0.5 * e @ Pe
        def fit(H, mean, var):                          # e = H x + noise, x ~ N(mean, var)
            d = Pe - P @ (H @ mean); A = H.T @ P @ H; M = np.diag(1 / var) + A
            g = H.T @ d; rest = e - H @ mean
            return -0.5 * (rest @ d - g @ np.linalg.solve(M, g)) - 0.5 * (np.linalg.slogdet(M)[1] + np.log(var).sum())
        for k in range(6):
            var = np.r_[1e-6, [SPREAD ** 2] * 3]
            options = [fit(m * f["weight"][c, k], np.array([1.0, 0, 0, 0]), var) for m in f["masses"]]           # after the joint
            options += [fit(m * f["weight"][c, k - 1], np.r_[1.0, end[k]], var) if k else null[r] for m in f["masses"]]  # before
            out[r, 0, k] = np.logaddexp.reduce(options) - np.log(len(options)) if f["lengths"] else -np.inf
            out[r, 1, k] = fit(f["friction"][c, k], np.zeros(size), np.full(size, FRICTION ** 2))
            out[r, 2, k] = fit(f["motor"][c, k], np.zeros(1), np.full(1, MOTOR_GAIN ** 2))
    return out, null


def largest_error(f):
    """The simple rule: the joint whose error grew most compared with normal cycles (sensor or motor)."""
    usual = f["mae"][f["used"]]; z = (f["mae"] - usual.mean(0)) / usual.std(0)
    return z, z.reshape(len(z), -1, 6).max(1).argmax(1) + 1


def name_joint(scores):
    """Most likely joint (1-6), adding up the three kinds of fault."""
    return np.logaddexp.reduce(scores, 1).argmax(1) + 1


def motor_ripple(f, which):
    """Extra evidence for a motor fault: does the ripple of joint k's motor grow? cycles x 6"""
    usual = f["ripple"][f["used"]]; z = (f["ripple"] - usual.mean(0)) / usual.std(0)
    P = np.linalg.inv(1.5 * ledoit_wolf(z[f["used"]])[0]); a = np.diag(P)[-6:]; var = 1 / (RIPPLE ** -2 + a); mean = var * (z[which] @ P)[:, -6:]
    return 0.5 * mean ** 2 / var - 0.5 * np.log(1 + RIPPLE ** 2 * a) + np.log(2) + norm.logcdf(mean / np.sqrt(var))


def loose_motor(f, which, size):
    """Motor fault where the motor torque of joint k may change in any smooth way. Log-likelihood, cycles x 6"""
    mu, cov, _ = usual_errors(f); P = np.linalg.inv(cov); out = np.zeros((len(which), 6))
    for r, c in enumerate(which):
        e = f["E"][c] - mu; Pe = P @ e
        for k, b in enumerate(f["motor_part"]):
            M = np.eye(len(b)) / size ** 2 + P[np.ix_(b, b)]
            out[r, k] = -0.5 * e @ Pe + 0.5 * Pe[b] @ np.linalg.solve(M, Pe[b]) - 0.5 * (np.linalg.slogdet(M)[1] + 2 * len(b) * np.log(size))
    return out


def versions(f, which):
    """Scores of every version that was compared. "physics" is the one now used; the others are only needed for the fair test."""
    base, _ = explain(f, which); ripple = motor_ripple(f, which); out = {}
    for name, size in (("basic", None), ("loose_wide", 1.0), ("loose", 0.3)):
        s = base.copy()
        if size: s[:, 2] = np.logaddexp(s[:, 2], loose_motor(f, which, size)) - np.log(2)
        out[name] = s; s = s.copy(); s[:, 2] += ripple
        out[{"basic": "ripple", "loose_wide": "loose_wide_ripple", "loose": "physics"}[name]] = s
    return out
