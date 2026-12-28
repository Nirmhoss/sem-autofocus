"""Frozen inference functions and fitted model classes extracted from Probe11."""
from __future__ import annotations
import hashlib
import itertools
import math
import numpy
import numpy as np
import scipy.special
import sem_fastgym.simulator

class controller_history_HistoryController:
    pass

class agreement_AgreementController(controller_history_HistoryController):
    pass

class agent_Controller(agreement_AgreementController):
    pass

class history_Predictor:

    def predict(self, x):
        a = numpy.atleast_2d(x).astype('f4', copy=False)
        out = []
        for i in range(0, len(a), 2048):
            b = a[i:i + 2048]
            idx = numpy.broadcast_to(self.roots, (len(b), len(self.roots)))
            rows = numpy.arange(len(b))[:, None]
            for _ in range(self.depth):
                idx = numpy.where(b[rows, self.col[idx]] > self.cut[idx], self.right[idx], self.left[idx])
            out.append(self.prob[idx].mean(axis=1))
        raw = numpy.concatenate(out)
        return (raw, numpy.interp(raw, self.policy['iso_x'], self.policy['iso_y']))

    def allowed(self, raw, cal, groups):
        limits = numpy.asarray(self.policy['limits'] + [-1.0])
        return (raw <= limits[groups]) & (cal <= 0.005) & (groups >= 0)

class agreement_Agreement(history_Predictor):

    def allowed(self, raw, cal, groups):
        return (raw <= 0.01) & (groups >= 0) & (groups % 2 == 1)

def world_forward(a, params):
    h = numpy.maximum(0, a @ params[0] + params[1])
    k = numpy.maximum(0, h @ params[2] + params[3])
    return (h, k, k @ params[4] + params[5])

def bundle_unc_infer_q(net, x):
    o = world_forward(((x - net['center']) / net['scale']).clip(-6, 6), [net['p' + str(j)] for j in range(6)])[2]
    return ((o[:, :336:14] * net['sy'][0]).astype('d'), (numpy.exp(o[:, 336:360].clip(-2.8, 1.3)) * net['sy'][0]).astype('d'))

class bundle_unc_Forecast:

    def predict(self, x):
        pred = [bundle_unc_infer_q(net, x) for net in self.members]
        means, sds = map(numpy.stack, zip(*pred))
        m, s = pred[0]
        return (m, s, s * self.scale, means.mean(0), numpy.sqrt((sds * sds).mean(0) + means.var(0)))

class controller_optimum_Controller(agent_Controller):
    pass

pixels_SIDE = 9

pixels_CELLS = 12

def pixels_windows(image, rng=None):
    """Stratified subpixel-free views. Native pixels, no image resizing."""
    grid = numpy.lib.stride_tricks.sliding_window_view(image, (pixels_SIDE, pixels_SIDE))
    side = pixels_CELLS if rng is not None else 32
    u, v = numpy.indices((side, side))

    def indices(t, length):
        jitter = rng.random(t.shape) if rng is not None else 0.5
        return numpy.floor((t + jitter) * (length - 12) / side).astype(int) + 6
    patches = grid[indices(u, grid.shape[0]), indices(v, grid.shape[1])]
    return patches.reshape(side ** 2, pixels_SIDE ** 2)

def pixels_normalize(patches):
    a = patches.astype('f4')
    a -= a.mean(axis=-1, keepdims=True)
    return a / numpy.sqrt((a * a).mean(axis=(-2, -1), keepdims=True) + 1.0)

pixels_ROT = np.array([[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80], [8, 17, 26, 35, 44, 53, 62, 71, 80, 7, 16, 25, 34, 43, 52, 61, 70, 79, 6, 15, 24, 33, 42, 51, 60, 69, 78, 5, 14, 23, 32, 41, 50, 59, 68, 77, 4, 13, 22, 31, 40, 49, 58, 67, 76, 3, 12, 21, 30, 39, 48, 57, 66, 75, 2, 11, 20, 29, 38, 47, 56, 65, 74, 1, 10, 19, 28, 37, 46, 55, 64, 73, 0, 9, 18, 27, 36, 45, 54, 63, 72], [80, 79, 78, 77, 76, 75, 74, 73, 72, 71, 70, 69, 68, 67, 66, 65, 64, 63, 62, 61, 60, 59, 58, 57, 56, 55, 54, 53, 52, 51, 50, 49, 48, 47, 46, 45, 44, 43, 42, 41, 40, 39, 38, 37, 36, 35, 34, 33, 32, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0], [72, 63, 54, 45, 36, 27, 18, 9, 0, 73, 64, 55, 46, 37, 28, 19, 10, 1, 74, 65, 56, 47, 38, 29, 20, 11, 2, 75, 66, 57, 48, 39, 30, 21, 12, 3, 76, 67, 58, 49, 40, 31, 22, 13, 4, 77, 68, 59, 50, 41, 32, 23, 14, 5, 78, 69, 60, 51, 42, 33, 24, 15, 6, 79, 70, 61, 52, 43, 34, 25, 16, 7, 80, 71, 62, 53, 44, 35, 26, 17, 8], [0, 9, 18, 27, 36, 45, 54, 63, 72, 1, 10, 19, 28, 37, 46, 55, 64, 73, 2, 11, 20, 29, 38, 47, 56, 65, 74, 3, 12, 21, 30, 39, 48, 57, 66, 75, 4, 13, 22, 31, 40, 49, 58, 67, 76, 5, 14, 23, 32, 41, 50, 59, 68, 77, 6, 15, 24, 33, 42, 51, 60, 69, 78, 7, 16, 25, 34, 43, 52, 61, 70, 79, 8, 17, 26, 35, 44, 53, 62, 71, 80], [72, 73, 74, 75, 76, 77, 78, 79, 80, 63, 64, 65, 66, 67, 68, 69, 70, 71, 54, 55, 56, 57, 58, 59, 60, 61, 62, 45, 46, 47, 48, 49, 50, 51, 52, 53, 36, 37, 38, 39, 40, 41, 42, 43, 44, 27, 28, 29, 30, 31, 32, 33, 34, 35, 18, 19, 20, 21, 22, 23, 24, 25, 26, 9, 10, 11, 12, 13, 14, 15, 16, 17, 0, 1, 2, 3, 4, 5, 6, 7, 8], [80, 71, 62, 53, 44, 35, 26, 17, 8, 79, 70, 61, 52, 43, 34, 25, 16, 7, 78, 69, 60, 51, 42, 33, 24, 15, 6, 77, 68, 59, 50, 41, 32, 23, 14, 5, 76, 67, 58, 49, 40, 31, 22, 13, 4, 75, 66, 57, 48, 39, 30, 21, 12, 3, 74, 65, 56, 47, 38, 29, 20, 11, 2, 73, 64, 55, 46, 37, 28, 19, 10, 1, 72, 63, 54, 45, 36, 27, 18, 9, 0], [8, 7, 6, 5, 4, 3, 2, 1, 0, 17, 16, 15, 14, 13, 12, 11, 10, 9, 26, 25, 24, 23, 22, 21, 20, 19, 18, 35, 34, 33, 32, 31, 30, 29, 28, 27, 44, 43, 42, 41, 40, 39, 38, 37, 36, 53, 52, 51, 50, 49, 48, 47, 46, 45, 62, 61, 60, 59, 58, 57, 56, 55, 54, 71, 70, 69, 68, 67, 66, 65, 64, 63, 80, 79, 78, 77, 76, 75, 74, 73, 72]],dtype='int64')

def pixels_forward(w, x):
    responses = x @ w['kernel']
    energy = (responses ** 2).mean(axis=1) + 0.001
    f = numpy.log(energy)
    f -= f.mean(axis=1, keepdims=True)
    h = numpy.tanh(f @ w['hidden'] + w['bias'])
    scores = (h @ w['head'])[:, 0] + w['offset'][0]
    return (scores, h, (responses, energy, f))

def pixels_scores(nets, image):
    patches = pixels_windows(image)
    x = pixels_normalize(patches[:, pixels_ROT].transpose(1, 0, 2).copy())
    return numpy.array([pixels_forward(w, x)[0].mean(dtype='f8') for w in nets])

class controller_contrast_Controller(controller_optimum_Controller):

    def classify(self, image):
        key = hashlib.sha256(image.tobytes()).digest()
        if key not in self.cache:
            self.cache[key] = pixels_scores(self.nets, image)
        return self.cache[key]

controller_attention_enc_LENGTH = 18

def search_quality(a, b, g):
    return math.log(max(a, 1e-08)) + math.log(max(b, 1e-08)) + 0.25 * math.log(max(g, 1e-12))

def gate_features(row):
    a, b, g = map(float, row[:3])
    return (search_quality(a, b, g), math.log(max(g, 1e-12)), math.log(max(a, 1e-08)), math.log(max(b, 1e-08)))

def optimum_signal(row):
    a = gate_features(row)
    b = [math.log(max(1e-20, float(row[j]))) for j in (3, 4, 5, 6, 18, 19, 20, 21)]
    c, x, y, h, m = map(float, (row[7], row[64], row[65], row[63], row[62]))
    return (*a, *b, c, x, y, (x * x + y * y) ** 0.5, math.log(max(h, 1e-20)), m, b[0] - a[1], b[2] - b[3], b[4] - b[5], b[4] - b[6])

def position_signal(row):
    return (*gate_features(row), *(math.log(max(1e-12, float(t))) for t in row[30:38]), float(row[64]), float(row[65]))

def sequence_signal(row):
    return [*optimum_signal(row), *position_signal(row)[4:12]]

sequence_enc_LENGTH = 18

sequence_WIDTH = 51

sequence_SCALES = np.array([0.5, 0.15000000596046448, 0.30000001192092896, 0.25, 0.20000000298023224, 0.20000000298023224, 0.15000000596046448, 0.15000000596046448, 1.0, 0.6000000238418579, 0.3499999940395355, 0.20000000298023224, 0.10000000149011612, 0.3499999940395355, 0.3499999940395355, 0.25, 0.4000000059604645, 0.05999999865889549, 0.15000000596046448, 0.15000000596046448, 0.8999999761581421, 0.8999999761581421, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5],dtype='float32')

sequence_SUMMARY = ['count', 'age', 'current', 'neighbors', 'axes', 'pairs', 'dq', 'dg', 'du', 'dv', 'span_z', 'span_x', 'span_y', 'z-', 'z+', 'x-', 'x+', 'y-', 'y+', 'q_range', 'g_range', 'summary']

def inventory_require(condition, message):
    if not condition:
        raise RuntimeError(message)

def sequence_tokens(points, feats, n):
    b = len(n)
    i = numpy.arange(b)
    t = numpy.arange(sequence_enc_LENGTH)[None, :]
    valid = t < n[:, None]
    peak = numpy.where(valid, feats[:, :, 0], -numpy.inf).argmax(1)
    target = points[i, peak]
    rel = points - target[:, None, :]
    delta = feats - feats[i, peak][:, None, :]
    dist = numpy.abs(rel).sum(2)
    adj = (dist == 1) & valid
    axes = numpy.stack([adj & (rel[:, :, j // 2] == 2 * (j % 2) - 1) for j in range(6)], axis=2)
    occupied = axes.any(axis=1)
    covered = occupied.reshape(b, 3, 2).any(2).sum(1)
    span = ((rel != 0) & valid[:, :, None]).any(axis=1)
    z = numpy.zeros((b, sequence_enc_LENGTH + 1, sequence_WIDTH), dtype='f4')
    z[:, 1:, :30] = numpy.arcsinh(delta / sequence_SCALES)
    step = numpy.diff(points, axis=1, prepend=points[:, :1])
    qg = numpy.diff(feats[:, :, :2], axis=1, prepend=feats[:, :1, :2])
    f = z[:, 1:, 30:]
    f[:, :, :3] = rel * 0.55
    f[:, :, 3:6] = step * 0.5
    f[:, :, 6] = t / 10
    f[:, :, 7] = (n[:, None] - 1 - t) / 10
    f[:, :, 8] = t == peak[:, None]
    f[:, :, 9] = t == n[:, None] - 1
    f[:, :, 10] = dist * 0.35
    f[:, :, 11] = adj
    f[:, :, 12:18] = axes
    f[:, :, 18:20] = numpy.arcsinh(qg / sequence_SCALES[:2])
    z[:, 1:][~valid] = 0.0
    gaps = -numpy.where((valid & (t != peak[:, None]))[:, :, None], delta[:, :, :4], -numpy.inf).max(1)
    spread = -numpy.where(valid[:, :, None], delta[:, :, :2], numpy.inf).min(1)
    k = occupied.sum(1)
    z[:, 0, :len(sequence_SUMMARY)] = numpy.column_stack([n / 10, (n - 1 - peak) / 5, peak == n - 1, k / 3, covered / 2, (k - covered) / 2, numpy.arcsinh(gaps / sequence_SCALES[:4]), span, occupied, numpy.arcsinh(spread / sequence_SCALES[:2]), numpy.ones(b)])
    inventory_require(numpy.isfinite(z).all(), 'Invalid token')
    return (z, target, span.all(1))

encoder_LAYERS = 2

def encoder_norm(x):
    a = x - x.mean(-1, keepdims=True)
    inv = ((a * a).mean(-1, keepdims=True) + 1e-05) ** (-0.5)
    return (a * inv, inv)

encoder_HEADS = 3

def encoder_heads(x):
    b, t, _ = x.shape
    return x.reshape(b, t, encoder_HEADS, -1).transpose(0, 2, 1, 3)

def encoder_soft(x):
    z = numpy.exp(x - x.max(-1, keepdims=True))
    return z / z.sum(-1, keepdims=True)

def encoder_swap(x):
    return x.swapaxes(-1, -2)

encoder_SCALE = 0.3535533905932738

encoder_D = 24

def encoder_merge(x):
    return x.transpose(0, 2, 1, 3).reshape(len(x), -1, encoder_D)

def encoder_dnorm(d, a, inv):
    return inv * (d - d.mean(-1, keepdims=True) - a * (a * d).mean(-1, keepdims=True))

def encoder_forward(w, x, counts, y=None):
    """Token 0 summarizes observed coverage. The remaining tokens form one prefix."""

    def lin(k, z):
        return z @ w[k] + w[k + 'b']
    grad = {}

    def back(k, z, d):
        a = z.reshape(-1, z.shape[-1])
        b = d.reshape(-1, d.shape[-1])
        grad[k] = a.T @ b
        grad[k + 'b'] = b.sum(0)
        return d @ w[k].T
    h = lin('in', x)
    pad = numpy.arange(x.shape[1])[None, None, None, :] > counts[:, None, None, None]
    cache = []
    for i in range(encoder_LAYERS):
        k = str(i)
        a, ai = encoder_norm(h)
        q, key, v = map(encoder_heads, numpy.split(lin('qkv' + k, a), 3, axis=-1))
        att = encoder_soft(numpy.where(pad, -1000000.0, q @ encoder_swap(key) * encoder_SCALE))
        z = encoder_merge(att @ v)
        h = h + lin('mix' + k, z)
        b, bi = encoder_norm(h)
        u = numpy.tanh(lin('up' + k, b))
        h = h + lin('down' + k, u)
        if y is not None:
            cache.append((a, ai, q, key, v, att, z, b, bi, u))
    result, inv = encoder_norm(h[:, 0])
    logits = lin('out', result)
    proba = numpy.c_[encoder_soft(logits[:, :9]), encoder_soft(logits[:, 9:])]
    if y is None:
        return proba
    ix = numpy.arange(len(x))
    loss = -numpy.mean(numpy.log(proba[ix, y[:, 0]] + 1e-30) + 0.5 * numpy.log(proba[ix, 9 + y[:, 1]] + 1e-30))
    dl = proba.copy()
    dl[ix, y[:, 0]] -= 1
    dl[ix, 9 + y[:, 1]] -= 1
    dl[:, 9:] *= 0.5
    dl /= len(x)
    dh = numpy.zeros_like(h)
    dh[:, 0] = encoder_dnorm(back('out', result, dl), result, inv)
    for i in reversed(range(encoder_LAYERS)):
        k = str(i)
        a, ai, q, key, v, att, z, b, bi, u = cache[i]
        du = back('down' + k, u, dh) * (1 - u * u)
        dh += encoder_dnorm(back('up' + k, b, du), b, bi)
        dz = encoder_heads(back('mix' + k, z, dh))
        da = dz @ encoder_swap(v)
        dv = encoder_swap(att) @ dz
        ds = att * (da - (att * da).sum(-1, keepdims=True)) * encoder_SCALE
        da = numpy.concatenate([encoder_merge(ds @ key), encoder_merge(encoder_swap(ds) @ q), encoder_merge(dv)], axis=-1)
        dh += encoder_dnorm(back('qkv' + k, a, da), a, ai)
    back('in', x, dh)
    return (loss, grad)

def sequence_risk(p):
    return numpy.maximum(p[:, 1:9].sum(1), p[:, 10])

def sequence_actions(p, wide, twice, span, agree, local, limit):
    r = sequence_risk(p)
    soft = wide & span
    return dict(baseline=wide & False, wide_only=twice, span_only=twice & span, local_only=wide & local, primary=soft & (r <= 0.005), strict=soft & (r <= 0.001), moderate=soft & (r <= 0.02), inner=soft & (r <= limit), double=twice & span & (r <= 0.02), local=wide & local & (r <= 0.02), repeat=soft & (r <= 0.005), attention=agree & (r <= 0.001), novelty=soft & (p[:, 10] <= 0.005), location=soft & (p[:, 1:9].sum(1) <= 0.005))

def scan_attention_actions(p, wide, twice, span, agree, local, limit):
    votes = sequence_actions(p, wide, twice, span, agree, local, limit)
    votes.update(span_single=wide & span, single_only=wide)
    return votes

class controller_attention_Controller(controller_contrast_Controller):

    def decision(self, io, p, x, wide, twice):
        n = numpy.array([len(io.frames)])
        pts = numpy.zeros((1, controller_attention_enc_LENGTH, 3), 'i4')
        values = numpy.zeros((1, controller_attention_enc_LENGTH, 30), 'f4')
        pts[0, :n[0]] = list(io.frames)
        values[0, :n[0]] = [sequence_signal(t) for t in io.frames.values()]
        z, q, span = sequence_tokens(pts, values, n)
        inventory_require(tuple(q[0]) == p, 'Candidate changed')
        pred = encoder_forward(self.transformer, z, n)
        votes = scan_attention_actions(pred, wide, twice, span, min(x[7:10]) >= 0, x[4] == 3, self.limit)
        return ({k: bool(numpy.asarray(item).item()) for k, item in votes.items()}, pred[0])

class probe11_pinned_hybrid_Hybrid(controller_attention_Controller):

    def decision(self, io, p, x, wide, twice):
        votes, scores = super().decision(io, p, x, wide, twice)
        if votes['primary'] or votes['local_only']:
            self.signal = 'both' if votes['primary'] and votes['local_only'] else 'primary' if votes['primary'] else 'local_only'
        votes['primary'] = votes['primary'] or votes['local_only']
        return (votes, scores)

controller_gp_FIELDS = ['min_z', 'max_probability', 'union_sum', 'max_ei', 'max_mean', 'max_sd', 'point_upper', 'joint_upper', 'worst_index']

def kriging_matern(d2, theta, deriv=False):
    """Matérn 5/2. Length scales for Z,X,Y, marginal scale, measurement noise."""
    pars = numpy.exp(theta)
    z = d2 * (5 / pars[:3] ** 2)
    r2 = z.sum(-1)
    r = numpy.sqrt(r2)
    f = numpy.exp(-r) * pars[3] ** 2
    k = f * (1 + r + r2 / 3)
    if deriv:
        return (k, z * ((1 + r) * f / 3)[..., None])
    return k

def kriging_lookup(params):
    return kriging_matern((numpy.indices((33, 33, 33)).reshape(3, -1).T - 16) ** 2, numpy.asarray(params))

def kriging_grid_code(a):
    if numpy.abs(a).max() > 16:
        raise ValueError('Displacement range')
    return (a + 16) @ numpy.array([1089, 33, 1], numpy.int32)

def kriging_posterior(theta, points, values, grid):
    table = kriging_lookup(tuple(theta))
    b, n = values.shape
    shift = points - points[numpy.arange(b), values.argmax(1)][:, None, :]
    gap = values - values.max(1, keepdims=True)
    cov = table[kriging_grid_code(shift[:, :, None] - shift[:, None, :])]
    noise = numpy.exp(2 * theta[4])
    cov += numpy.eye(n) * noise
    codes = kriging_grid_code(shift[:, :, None] - grid[None, None])
    cross = table[codes]
    seen = (codes == len(table) // 2).any(1)
    inv = numpy.linalg.inv(cov)
    r = inv.sum(2)
    denom = r.sum(1, keepdims=True)
    level = (r * gap).sum(1, keepdims=True) / denom
    weight = inv @ cross
    mu = level + ((gap - level)[:, None, :] @ weight)[:, 0]
    var = numpy.exp(2 * theta[3]) + noise - (cross * weight).sum(1) + (1 - weight.sum(1)) ** 2 / denom
    if not (numpy.isfinite(var).all() and numpy.isfinite(mu).all() and (var.min() > 0)):
        raise ValueError('Posterior')
    return (mu, numpy.sqrt(var), seen)

controller_gp_GRID = np.array([[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1], [-1, -1, -1], [-1, -1, 0], [-1, -1, 1], [-1, 0, -1], [-1, 0, 1], [-1, 1, -1], [-1, 1, 0], [-1, 1, 1], [0, -1, -1], [0, -1, 1], [0, 1, -1], [0, 1, 1], [1, -1, -1], [1, -1, 0], [1, -1, 1], [1, 0, -1], [1, 0, 1], [1, 1, -1], [1, 1, 0], [1, 1, 1], [-2, 0, 0], [2, 0, 0], [0, -2, 0], [0, 2, 0], [0, 0, -2], [0, 0, 2]],dtype='int32')

def process_gp_forecast(mu, sd, seen, limits):
    z = -mu / sd
    risk = numpy.where(seen, 0.0, scipy.special.ndtr(-z))
    ei = mu * risk + sd * numpy.exp(-0.5 * z * z) / numpy.sqrt(2 * numpy.pi)

    def top(a):
        return numpy.where(seen, -numpy.inf, a).max(1)
    return numpy.column_stack([-top(-z), risk.max(1), risk.sum(1), top(ei), top(mu), top(sd), top(mu + limits['local']['point'] * sd), top(mu + limits['local']['joint'] * sd), risk.argmax(1)])

process_gp_gp_Z95 = 1.6448536269514722

def process_gp_step_scores(f, x, prior, limits):
    local = (x[:, 7:10].min(1) >= 0) & (x[:, 4] == 3)
    once = local & prior
    safe = f[:, 7] < 0
    return dict(baseline=local & False, geometry=local, prior_once=once, primary=once & safe, point=once & (f[:, 6] < 0), raw=once & (f[:, 0] > process_gp_gp_Z95), mean=once & (f[:, 4] < 0), ei=once & (f[:, 3] < 0.001), union=once & (f[:, 2] <= 0.05), gp_only=local & safe, gp99=local & (f[:, 0] > limits['local']['joint99']))

def optimum_groups(x):
    agree = numpy.min(x[:, 7:10], axis=1) >= 0
    return numpy.where(agree, numpy.where(x[:, 2] == 1, 0, numpy.where(x[:, 4] < 3, 1, numpy.clip(x[:, 3] - 1, 2, 4))), -1).astype(int)

def process_gp_matches(x, old, minima):
    g = optimum_groups(x)
    return (g >= 0) & (2 * old[:, 1] + old[:, 2] < numpy.asarray(minima)[g])

def process_gp_complete_votes(v, prior_again, gp_again):
    return dict(**v, prior_repeat=prior_again, gp_repeat=gp_again, both=v['primary'] | prior_again, both_point=v['point'] | prior_again, both_raw=v['raw'] | prior_again)

class controller_gp_Controller(probe11_pinned_hybrid_Hybrid):

    def decision(self, io, p, x, wide, twice):
        prior, _ = super().decision(io, p, x, wide, twice)
        if prior['primary'] or self.mode == 'baseline':
            return (prior, numpy.zeros(len(controller_gp_FIELDS)))
        coords = numpy.array(list(io.frames), 'i4')
        vals = numpy.array([gate_features(r)[0] for r in io.frames.values()])
        inventory_require(tuple(coords[vals.argmax()]) == p, 'Candidate changed')
        mu, sd, k = kriging_posterior(self.theta, coords[None], vals[None], controller_gp_GRID)
        f = process_gp_forecast(mu, sd, k, self.limits)
        old = self.detector.predict(x)
        v = process_gp_step_scores(f, x[None], process_gp_matches(x[None], old, self.minima), self.limits)
        n = len(coords)

        def twice_now(key):
            yes = bool(v[key][0])
            twice = yes and self.last.get(key) == (n - 1, p)
            self.last[key] = (n, p) if yes else None
            return numpy.array([twice])
        flags = process_gp_complete_votes(v, twice_now('prior_once'), twice_now('gp_only'))
        for key, items in flags.items():
            if items[0]:
                self.first.setdefault(key, (n, p, float(f[0, 0])))
        yes = bool(flags[self.mode][0])
        if yes:
            self.gp_cut = n
        return ({'primary': yes}, f[0])

class future_policy_FutureModel:

    def predict(self, x):
        x = numpy.atleast_2d(x).astype('f4', copy=False)
        idx = numpy.broadcast_to(self.roots, (len(x), len(self.roots)))
        rows = numpy.arange(len(x))[:, None]
        for _ in range(self.depth):
            go = x[rows, self.col[idx]] > self.cut[idx]
            idx = numpy.where(go, self.right[idx], self.left[idx])
        return self.value[idx].mean(axis=1, dtype='f8')

class joint_policy_Joint(future_policy_FutureModel):
    pass

class learning_Predictor:

    def predict(self, x):
        x = numpy.atleast_2d(x).astype('f', copy=False)
        r = numpy.arange(len(x))[:, None]
        j = numpy.broadcast_to(self.roots, (len(x), len(self.roots)))
        for _ in range(int(self.depth)):
            j = numpy.where(x[r, self.col[j]] > self.cut[j], self.right[j], self.left[j])
        return self.values[j].mean(1)

class move3_MoveModel:

    def infer(self, x):
        a = numpy.atleast_2d(x).astype('f4')
        rows = numpy.arange(len(a))[:, None]
        idx = numpy.broadcast_to(self.roots, (len(a), len(self.roots)))
        for _ in range(self.depth):
            go = a[rows, self.col[idx]] > self.cut[idx]
            idx = numpy.where(go, self.right[idx], self.left[idx])
        out = self.value[idx]
        return (out.mean(axis=1), out.std(axis=1))

next_frame_CHANNELS = [0, 30, 31, 32, 33, 34, 35, 36, 37, 64, 65, 1]

def next_frame_transform(x):
    y = numpy.array(x[..., next_frame_CHANNELS], dtype='f8', copy=True)
    y[..., :9] = numpy.log(numpy.maximum(1e-12, y[..., :9]))
    y[..., 11] = numpy.log(numpy.maximum(1e-08, y[..., 11]))
    return y

def control_add(p, d):
    return (p[0] + d[0], p[1] + d[1], p[2] + d[2])

next_frame_AXES = ((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1))

next_frame_BASIS = np.array([[0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125], [0.11548494156391084, 0.04783542904563623, -0.047835429045636216, -0.11548494156391084, -0.11548494156391086, -0.04783542904563629, 0.04783542904563625, 0.11548494156391081], [0.04783542904563622, 0.11548494156391084, 0.11548494156391084, 0.04783542904563624, -0.04783542904563621, -0.11548494156391081, -0.11548494156391083, -0.0478354290456363], [0.08838834764831845, -0.08838834764831843, -0.08838834764831846, 0.08838834764831842, 0.08838834764831846, -0.08838834764831834, -0.08838834764831839, 0.08838834764831832], [0.08838834764831845, 0.08838834764831845, -0.08838834764831843, -0.08838834764831846, 0.08838834764831842, 0.08838834764831854, -0.08838834764831849, -0.08838834764831856]],dtype='float64')

def next_frame_describe(c, adj, mask):
    delta = numpy.where(mask[..., None], adj - c[..., None, :], 0.0)
    harmonics = delta[..., 1:9] @ next_frame_BASIS.T
    sub = numpy.concatenate([mask[..., None], -(delta[..., 0] + delta[..., 11])[..., None], delta[..., [0, 11, 9, 10]], harmonics], axis=-1)
    d = (delta[..., 1, :] - delta[..., 0, :]) * 0.5
    k = -delta[..., 1, :] - delta[..., 0, :]
    u, w = (d[..., 1:9], k[..., 1:9])
    return numpy.concatenate([c, sub.reshape((*c.shape[:-1], -1)), d, k, u @ next_frame_BASIS.T, w @ next_frame_BASIS.T, u / (0.03 + numpy.abs(w)) @ next_frame_BASIS.T], axis=-1).astype('f4')

class next_frame_Ranker:

    def predict(self, x):
        a = numpy.atleast_2d(x).astype('f4', copy=False)
        idx = numpy.broadcast_to(self.roots, (len(a), len(self.roots)))
        rows = numpy.arange(len(a))[:, None]
        for _ in range(self.depth):
            go = a[rows, self.col[idx]] > self.cut[idx]
            idx = numpy.where(go, self.right[idx], self.left[idx])
        return self.value[idx].mean(axis=1)

    def score(self, io, p, measured):
        if hasattr(io, 'local_score'):
            return io.local_score(p, measured)
        c = next_frame_transform(io.frames[p])
        adj = numpy.stack([next_frame_transform(io.frames[control_add(p, d)]) if d in measured else c for d in next_frame_AXES])
        mask = numpy.array([d in measured for d in next_frame_AXES])
        return self.predict(next_frame_describe(c, adj, mask))[0]

class optimum_Detector:

    def predict(self, x):
        a = numpy.atleast_2d(x).astype('f4', copy=False)
        out = []
        for i in range(0, len(a), 2048):
            b = a[i:i + 2048]
            idx = numpy.broadcast_to(self.roots, (len(b), len(self.roots)))
            rows = numpy.arange(len(b))[:, None]
            for _ in range(self.depth):
                idx = numpy.where(b[rows, self.col[idx]] > self.cut[idx], self.right[idx], self.left[idx])
            out.append(self.prob[idx].mean(axis=1))
        return numpy.concatenate(out)

class pi_mix_Mix:

    def predict(self, x):
        x = numpy.atleast_2d(x)
        if self.mode == 'full':
            return self.pi3.predict(x)
        if self.mode == 'half':
            return (self.base.predict(x) + self.pi3.predict(x)) * 0.5
        use = x[:, 0] < 9
        if self.mode == 'late':
            use = ~use
        else:
            assert self.mode == 'early'
        out = numpy.empty((len(x), 4, 3))
        for mask, model in [(use, self.pi3), (~use, self.base)]:
            if mask.any():
                out[mask] = model.predict(x[mask])
        return out

class position_Position:

    def predict(self, x):
        a = numpy.atleast_2d(x).astype('f4', copy=False)
        results = []
        for i in range(0, len(a), 2048):
            b = a[i:i + 2048]
            idx = numpy.broadcast_to(self.roots, (len(b), len(self.roots)))
            rows = numpy.arange(len(b))[:, None]
            for _ in range(self.depth):
                idx = numpy.where(b[rows, self.col[idx]] > self.cut[idx], self.right[idx], self.left[idx])
            results.append(self.value[idx])
        return numpy.concatenate(results)

def route_policy_locate(m, x):
    x = numpy.atleast_2d(x).astype('f4', copy=False)
    rows = numpy.arange(len(x))[:, None]
    idx = numpy.broadcast_to(m.roots, (len(x), len(m.roots)))
    for _ in range(m.depth):
        idx = numpy.where(x[rows, m.col[idx]] > m.cut[idx], m.right[idx], m.left[idx])
    return idx

class route_policy_RouteModel:

    def predict(self, ids, features):
        out = []
        for block in numpy.array_split(ids, max(1, (len(ids) + 127) // 128)):
            ptr = self.leaf_index[block]
            out.append((self.totals[ptr] / (self.counts[ptr, None, None, None] + 3.0)).mean(axis=1))
        head = self.value[route_policy_locate(self, features)].mean(axis=1, dtype='f8')
        return (numpy.concatenate(out), head)

class fit_Trees:

    def predict(self, x):
        z = ((x - self.mu) / self.scale).astype(numpy.float32)
        assert numpy.isfinite(z).all()
        idx = numpy.broadcast_to(self.starts, (len(x), self.n))
        rows = numpy.arange(len(x))[:, None]
        for _ in range(self.depth):
            go = z[rows, self.col[idx]] > self.cut[idx]
            idx = numpy.where(go, self.right[idx], self.left[idx])
        return self.value[idx].mean(axis=1)

class stop_policy_Forest:

    def score(self, x):
        x = numpy.asarray(x, dtype='f4')
        i = self.roots
        for _ in range(self.depth):
            i = numpy.where(x[self.cols[i]] > self.cut[i], self.right[i], self.left[i])
        return float(self.prob[i].mean())

class verify_live_Cached:

    def extract(self, image):
        key = hashlib.sha256(image.tobytes()).digest()
        if key not in self.cache:
            self.cache[key] = self.ext.extract(image)
        return self.cache[key]

position_AXES = ((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1))

position_NAMES = ['frames', 'since_peak', 'q_lead', 'g_lead', 'q_gain', 'g_gain', 'measured_neighbors', 'range_q', 'range_g', 'best_Q', 'best_log_G', 'best_log_U01', 'best_log_U02', 'best_b0_a0', 'best_b0_a1', 'best_b0_a2', 'best_b0_a3', 'best_b0_a4', 'best_b0_a5', 'best_b0_a6', 'best_b0_a7', 'best_cos2', 'best_sin2', 'start_minus_best_Q', 'start_minus_best_log_G', 'start_minus_best_log_U01', 'start_minus_best_log_U02', 'start_minus_best_b0_a0', 'start_minus_best_b0_a1', 'start_minus_best_b0_a2', 'start_minus_best_b0_a3', 'start_minus_best_b0_a4', 'start_minus_best_b0_a5', 'start_minus_best_b0_a6', 'start_minus_best_b0_a7', 'start_minus_best_cos2', 'start_minus_best_sin2', 'z_slope_Q', 'z_slope_log_G', 'z_slope_log_U01', 'z_slope_log_U02', 'z_slope_b0_a0', 'z_slope_b0_a1', 'z_slope_b0_a2', 'z_slope_b0_a3', 'z_slope_b0_a4', 'z_slope_b0_a5', 'z_slope_b0_a6', 'z_slope_b0_a7', 'z_slope_cos2', 'z_slope_sin2', 'z_curve_Q', 'z_curve_log_G', 'z_curve_log_U01', 'z_curve_log_U02', 'z_curve_b0_a0', 'z_curve_b0_a1', 'z_curve_b0_a2', 'z_curve_b0_a3', 'z_curve_b0_a4', 'z_curve_b0_a5', 'z_curve_b0_a6', 'z_curve_b0_a7', 'z_curve_cos2', 'z_curve_sin2', 'z_minus_measured', 'z_minus_dq', 'z_minus_dg', 'z_minus_du', 'z_minus_dv', 'z_plus_measured', 'z_plus_dq', 'z_plus_dg', 'z_plus_du', 'z_plus_dv', 'x_minus_measured', 'x_minus_dq', 'x_minus_dg', 'x_minus_du', 'x_minus_dv', 'x_plus_measured', 'x_plus_dq', 'x_plus_dg', 'x_plus_du', 'x_plus_dv', 'y_minus_measured', 'y_minus_dq', 'y_minus_dg', 'y_minus_du', 'y_minus_dv', 'y_plus_measured', 'y_plus_dq', 'y_plus_dg', 'y_plus_du', 'y_plus_dv', 'lag_0_z', 'lag_0_x', 'lag_0_y', 'lag_0_q', 'lag_0_g', 'lag_0_cos2', 'lag_0_sin2', 'lag_1_z', 'lag_1_x', 'lag_1_y', 'lag_1_q', 'lag_1_g', 'lag_1_cos2', 'lag_1_sin2', 'lag_2_z', 'lag_2_x', 'lag_2_y', 'lag_2_q', 'lag_2_g', 'lag_2_cos2', 'lag_2_sin2', 'lag_3_z', 'lag_3_x', 'lag_3_y', 'lag_3_q', 'lag_3_g', 'lag_3_cos2', 'lag_3_sin2', 'lag_4_z', 'lag_4_x', 'lag_4_y', 'lag_4_q', 'lag_4_g', 'lag_4_cos2', 'lag_4_sin2', 'lag_5_z', 'lag_5_x', 'lag_5_y', 'lag_5_q', 'lag_5_g', 'lag_5_cos2', 'lag_5_sin2', 'lag_6_z', 'lag_6_x', 'lag_6_y', 'lag_6_q', 'lag_6_g', 'lag_6_cos2', 'lag_6_sin2', 'lag_7_z', 'lag_7_x', 'lag_7_y', 'lag_7_q', 'lag_7_g', 'lag_7_cos2', 'lag_7_sin2', 'lag_8_z', 'lag_8_x', 'lag_8_y', 'lag_8_q', 'lag_8_g', 'lag_8_cos2', 'lag_8_sin2', 'lag_9_z', 'lag_9_x', 'lag_9_y', 'lag_9_q', 'lag_9_g', 'lag_9_cos2', 'lag_9_sin2', 'lag_10_z', 'lag_10_x', 'lag_10_y', 'lag_10_q', 'lag_10_g', 'lag_10_cos2', 'lag_10_sin2', 'lag_11_z', 'lag_11_x', 'lag_11_y', 'lag_11_q', 'lag_11_g', 'lag_11_cos2', 'lag_11_sin2', 'lag_12_z', 'lag_12_x', 'lag_12_y', 'lag_12_q', 'lag_12_g', 'lag_12_cos2', 'lag_12_sin2', 'lag_13_z', 'lag_13_x', 'lag_13_y', 'lag_13_q', 'lag_13_g', 'lag_13_cos2', 'lag_13_sin2', 'lag_14_z', 'lag_14_x', 'lag_14_y', 'lag_14_q', 'lag_14_g', 'lag_14_cos2', 'lag_14_sin2', 'lag_15_z', 'lag_15_x', 'lag_15_y', 'lag_15_q', 'lag_15_g', 'lag_15_cos2', 'lag_15_sin2', 'lag_16_z', 'lag_16_x', 'lag_16_y', 'lag_16_q', 'lag_16_g', 'lag_16_cos2', 'lag_16_sin2', 'lag_17_z', 'lag_17_x', 'lag_17_y', 'lag_17_q', 'lag_17_g', 'lag_17_cos2', 'lag_17_sin2', 'lag_18_z', 'lag_18_x', 'lag_18_y', 'lag_18_q', 'lag_18_g', 'lag_18_cos2', 'lag_18_sin2', 'lag_19_z', 'lag_19_x', 'lag_19_y', 'lag_19_q', 'lag_19_g', 'lag_19_cos2', 'lag_19_sin2']

def position_encode(points, values):
    n = len(points)
    peak = max(range(n), key=lambda j: values[j][0])
    p = points[peak]
    b = values[peak]
    qs = [v[0] for v in values]
    gs = [v[1] for v in values]
    lookup = dict(zip(points, values))
    adj = [lookup.get(control_add(p, d)) for d in position_AXES]
    a = values[0]
    x = [n, n - 1 - peak, b[0] - max(qs[:peak] + qs[peak + 1:], default=b[0]), b[1] - max(gs[:peak] + gs[peak + 1:], default=b[1]), b[0] - a[0], b[1] - a[1], sum((t is not None for t in adj)), max(qs) - min(qs), max(gs) - min(gs), *b]
    x.extend((u - v for u, v in zip(a, b)))
    if n >= 3:
        x.extend((0.5 * (u - v) for u, v in zip(values[1], values[2])))
        x.extend((2 * s - u - v for s, u, v in zip(a, values[1], values[2])))
    else:
        x.extend([0.0] * (2 * len(b)))
    for t in adj:
        x.extend((1, b[0] - t[0], b[1] - t[1], b[2] - t[2], b[3] - t[3]) if t else (0, 0, 0, 0, 0))
    for j in range(n - 1, -1, -1):
        m = points[j]
        v = values[j]
        x.extend((m[0] - p[0], m[1] - p[1], m[2] - p[2], v[0] - b[0], v[1] - b[1], v[-2] - b[-2], v[-1] - b[-1]))
    x.extend([0.0] * (7 * (20 - n)))
    inventory_require(1 <= n <= 20 and len(x) == len(position_NAMES), 'Invalid length')
    return (p, x)

def agent_infer(reg, requests):
    ps, x = zip(*requests)
    votes = reg.predict(x)
    mean = votes.mean(axis=1)
    delta = numpy.rint(mean).astype(int)
    support = (numpy.rint(votes) == delta[:, None]).all(2).mean(1)
    signed = ((votes * delta[:, None] > 0).mean(1) >= 0.75) | (delta == 0)
    long_ok = (abs(delta).sum(1) >= 2) & signed.all(1)
    return [(p, tuple(map(int, t)), float(s), bool(ok), tuple(map(float, u))) for p, t, s, ok, u in zip(ps, delta, support, long_ok, mean, strict=True)]

class agent_Tracking:

    def attach(self, reg=None):
        self.positions = []
        self.values = []
        self.estimates = []
        self.reg = reg
        return self

    def measure(self, pos, kind):
        result = super().measure(pos, kind)
        self.positions.append(pos)
        self.values.append(position_signal(self.frames[pos]))
        if self.reg is not None:
            p, x = position_encode(self.positions, self.values)
            self.estimates.append(agent_infer(self.reg, [(p, x)])[0])
        return result

def fit_design(q, plus, minus, ids, log):

    def take(x):
        return numpy.asarray(x[..., ids], dtype=numpy.float64)

    def change(a, b):
        dx = b - a
        dx[..., log] = numpy.log(numpy.maximum(0, b[..., log]) + 1e-12) - numpy.log(numpy.maximum(0, a[..., log]) + 1e-12)
        return dx
    a, b = (take(q), take(plus))
    pieces = [a, b, change(a, b)]
    if minus is not None:
        c = take(minus)
        pieces.extend([c, change(a, c)])
    return numpy.concatenate(pieces, axis=-1)

class verify_live_Live:

    def __init__(self, sim, ext, tr):
        self.sim, self.ext, self.tr = (sim, ext, tr)
        self.frames = {}
        self.path = []

    def measure(self, pos, kind):
        self.path.append(pos)
        image = self.sim.image if kind == 'start' else self.sim.acquire(*pos)
        x = self.ext.extract(image).values
        self.frames[pos] = x
        return (float(x[0]), float(x[1]))

    def estimate(self, p):
        tr = self.tr
        x = fit_design(self.frames[p], self.frames[control_add(p, (1, 0, 0))], self.frames[control_add(p, (-1, 0, 0))], tr.ids, tr.log)
        return tr.predict(x[None])[0]

    def stop(self):
        self.sim.stop()

class agent_Online(agent_Tracking, verify_live_Live):
    pass

class controller_contrast_Capture(agent_Online):

    def measure(self, pos, kind):
        result = super().measure(pos, kind)
        self.images[pos] = self.sim.image
        return result

gate_AXES = ((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1))

def gate_evidence(seen):
    best = max(seen, key=lambda k: seen[k][0])
    known = [control_add(best, d) in seen for d in gate_AXES]
    if not all((known[i] or known[i + 1] for i in (0, 2, 4))):
        return None
    s, g = seen[best][:2]
    ds = s - max((t[0] for k, t in seen.items() if k != best))
    dg = g - max((t[1] for k, t in seen.items() if k != best))
    return (best, sum(known), ds, dg)

def gate_accept(e, rules, seen=None):
    if e is None:
        return False
    p, n, ds, dg = e
    for limit, score, grad, *extra in rules:
        if n < limit or ds < score or dg < grad:
            continue
        if extra and (not all((seen[p][i] - max((r[i] for k, r in seen.items() if k != p)) >= gap for i, gap in enumerate(extra, 2)))):
            continue
        return True
    return False

class gate_StopNow(Exception):
    pass

class gate_StopMixin:

    def read(self, pos, kind):
        if kind in ('check', 'extra') and self.used >= 4:
            seen = {k: gate_features(row) for k, row in self.io.frames.items()}
            e = gate_evidence(seen)
            if gate_accept(e, self.rules, seen):
                dest = e[0]
                self.cut = self.used
                if dest != self.current:
                    super().read(dest, 'return')
                self.io.stop()
                raise gate_StopNow
        return super().read(pos, kind)

controller_ZERO = (0, 0, 0)

def controller_route(start, target):
    """Same Z,X,Y order and axis action set as the later PPO controllers."""
    pos = list(start)
    for i in range(3):
        while pos[i] != target[i]:
            pos[i] += max(-2, min(2, target[i] - pos[i]))
            yield tuple(pos)

def controller_cost(pos, target):
    return sum(((abs(x - y) + 1) // 2 for x, y in zip(pos, target)))

controller_NEIGHBORS = {1: ((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)), 2: ((-2, 0, 0), (2, 0, 0), (0, -2, 0), (0, 2, 0), (0, 0, -2), (0, 0, 2))}

controller_DIAGONALS = ((-1, -1, 0), (-1, 1, 0), (1, -1, 0), (1, 1, 0), (-1, 0, -1), (-1, 0, 1), (1, 0, -1), (1, 0, 1), (0, -1, -1), (0, -1, 1), (0, 1, -1), (0, 1, 1))

class controller_Finished(Exception):
    pass

class controller_Controller:

    def __init__(self, io, mode, limit):
        self.io, self.mode, self.limit = (io, mode, limit)
        self.axis = mode.startswith('axis_')
        self.extended = 'extended' in mode
        self.refine = self.extended or mode in ('refine', 'search_only', 'axis_refine', 'axis_search')
        self.current = controller_ZERO
        self.moves = self.used = 0
        self.seen = {}
        self.best = None
        self.forced = False
        self.centers = set()

    @property
    def free(self):
        return self.limit - self.used

    def read(self, pos, kind):
        a, b = self.io.measure(pos, kind)
        self.used += 1
        self.current, self.last = (pos, a)
        self.seen[pos] = math.log(max(a, 1e-08)) + math.log(max(b, 1e-08))
        if self.best is None or self.seen[pos] > self.seen[self.best]:
            self.best = pos
        return a

    def acquire(self, pos, kind):
        if self.refine and kind == 'positive':
            center = control_add(pos, (-1, 0, 0))
            if center in self.centers:
                self.stop()
            self.centers.add(center)
        path = controller_route(self.current, pos) if self.axis and self.used else (pos,)
        for dest in path:
            if self.best is not None and self.mode not in ('base', 'check'):
                need = controller_cost(dest, self.best) if self.axis or not self.refine else int(dest != self.best)
                if 1 + need > self.free:
                    self.forced = True
                    self.stop()
            self.read(dest, kind if dest == pos else 'transit')
        return self.last

    def estimate(self, center):
        return self.io.estimate(center)

    def back(self, target):
        if self.current == target:
            return
        if self.refine and (not self.axis):
            self.read(target, 'return')
        else:
            for dest in controller_route(self.current, target):
                self.read(dest, 'return')
                if self.axis and self.best == dest:
                    break

    def check(self):
        pos = self.current
        ns = [control_add(pos, d) for d in controller_NEIGHBORS[1]]
        missing = [q for q in ns if q not in self.seen]
        if self.free < 2 * len(missing) + 1:
            return
        for q in missing:
            self.read(q, 'check')
            self.read(pos, 'return')
        win = max(ns, key=self.seen.get)
        margin = math.log(1.07) if self.mode == 'reserve7' and (not self.forced) else 0
        if self.seen[win] > self.seen[pos] + margin:
            self.read(win, 'winner')

    def climb(self):
        rings = [controller_NEIGHBORS[1]]
        if self.extended:
            rings += [controller_DIAGONALS, controller_NEIGHBORS[2]]
        if self.axis:
            self.back(self.best)
        while self.free:
            anchor = self.best
            for ring in rings:
                for d in ring:
                    q = control_add(anchor, d)
                    if q in self.seen:
                        continue
                    if not self.axis:
                        if self.free > 1:
                            self.read(q, 'check')
                        continue
                    for dest in controller_route(self.current, q):
                        if 1 + controller_cost(dest, self.best) > self.free:
                            self.back(self.best)
                            return
                        self.read(dest, 'check')
                if self.best != anchor:
                    break
            if self.best == anchor:
                break
        self.back(self.best)

    def stop(self):
        if self.refine:
            self.climb()
        else:
            if self.mode in ('recall', 'combined') or self.forced:
                self.back(self.best)
            if self.mode not in ('base', 'recall'):
                self.check()
        assert self.used <= self.limit
        self.io.stop()
        raise controller_Finished

class efficient_BudgetStop(Exception):
    pass

efficient_ZERO = (0, 0, 0)

efficient_NEIGHBORS = {1: ((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)), 2: ((-2, 0, 0), (2, 0, 0), (0, -2, 0), (0, 2, 0), (0, 0, -2), (0, 0, 2))}

efficient_DIAGONALS = ((-1, -1, 0), (-1, 1, 0), (1, -1, 0), (1, 1, 0), (-1, 0, -1), (-1, 0, 1), (1, 0, -1), (1, 0, 1), (0, -1, -1), (0, -1, 1), (0, 1, -1), (0, 1, 1))

class efficient_Efficient(controller_Controller):

    def __init__(self, io, mode, limit):
        super().__init__(io, mode, limit)
        self.refine = True
        self.plan = mode.removeprefix('axis_')

    def visit(self, p, kind):
        if p in self.seen:
            return
        for dest in controller_route(self.current, p) if self.axis and self.used else (p,):
            if self.used and self.free < 1 + (controller_cost(dest, self.best) if self.axis else 1):
                raise efficient_BudgetStop
            self.read(dest, kind if dest == p else 'transit')

    def navigate(self):
        center = efficient_ZERO
        plan = self.plan
        for k in range(8):
            if center in self.centers:
                break
            self.centers.add(center)
            self.visit(center, 'correction' if k else 'start')
            if k and plan in ('short', 'jump', 'selective', 'wide') and (self.seen[center] < self.seen[self.best] - math.log(1.3)):
                break
            for d in efficient_NEIGHBORS[1][:2][::-1]:
                self.visit(control_add(center, d), 'probe')
            pred = tuple(map(float, self.estimate(center)))
            if plan.startswith('early') and max(map(abs, pred)) < 0.5:
                if center == self.best and min((self.seen[center] - self.seen[control_add(center, d)] for d in efficient_NEIGHBORS[1][:2])) > math.log(1.4):
                    raise efficient_BudgetStop
            if sum(map(abs, pred)) <= 1:
                break
            bound = 1 if plan.startswith(('cache', 'fast', 'early')) else 2 if plan == 'short' else 3
            gain = 1.5 if plan.startswith('long') else 1.0
            step = tuple((max(-bound, min(bound, math.floor(x * gain + 0.5))) for x in pred))
            if step == efficient_ZERO:
                break
            center = control_add(center, step)
            self.visit(center, 'correction')
            if plan in ('short', 'jump', 'selective', 'wide') and (k == 3 or max(map(abs, pred)) < 1.5):
                break

    def extras(self, p):
        if self.plan.endswith('rank'):
            drop = {d: self.seen[p] - self.seen[control_add(p, d)] for d in efficient_NEIGHBORS[1]}
            if min(drop.values()) >= math.log(1.2):
                return []

            def penalty(d):
                return sum((drop[tuple((x if i == j else 0 for j in range(3)))] for i, x in enumerate(d) if x))
            candidates = list(efficient_DIAGONALS) + list(itertools.product((-1, 1), repeat=3))
            return [d for d in sorted(candidates, key=penalty) if penalty(d) < math.log(1.5)]
        if self.plan.endswith(('smart', 'deep')):
            if all((self.seen[p] - self.seen[control_add(p, d)] >= math.log(1.2) for d in efficient_NEIGHBORS[1])):
                return []
            signs = tuple((self.better_sign(p, i) for i in range(3)))
            moves = [signs] + [tuple((0 if i == j else s for j, s in enumerate(signs))) for i in range(3)]
            if self.plan.endswith('deep'):
                moves += list(efficient_DIAGONALS) + list(itertools.product((-1, 1), repeat=3))
            return moves
        if self.plan.endswith('diag'):
            return list(efficient_DIAGONALS)
        if self.plan.endswith('pair'):
            return [d for d in efficient_DIAGONALS if d[0] == 0]
        if self.plan.endswith('pick'):
            return [tuple((a if j == i else b if j == k else 0 for j in range(3))) for i, k in ((1, 2), (0, 1), (0, 2)) for a in [self.better_sign(p, i)] for b in [self.better_sign(p, k)]]
        if self.plan not in ('selective', 'wide'):
            return []

        def estimate(d):
            return sum((self.seen[control_add(p, tuple((x if i == j else 0 for j in range(3))))] - self.seen[p] for i, x in enumerate(d) if x))
        if self.plan == 'wide':
            return list(efficient_DIAGONALS) + list(efficient_NEIGHBORS[2])
        ranked = sorted(((estimate(d), d) for d in efficient_DIAGONALS), reverse=True)
        return [d for delta, d in ranked[:3] if delta > -math.log(2)]

    def better_sign(self, p, i):
        return max((-1, 1), key=lambda sign: self.seen[control_add(p, tuple((sign if j == i else 0 for j in range(3))))])

    def polish(self):
        while self.free:
            p = self.best
            for d in efficient_NEIGHBORS[1]:
                self.visit(control_add(p, d), 'check')
                if self.best != p and self.plan.startswith(('fast', 'early', 'leap', 'long')):
                    break
            if self.best != p:
                continue
            for d in self.extras(p):
                self.visit(control_add(p, d), 'extra')
                if self.best != p:
                    break
            if self.best == p:
                break

def stop_policy_diagnostics(t):
    m = t.mean(axis=1)
    s = t.std(axis=1)
    return numpy.column_stack((m, s.mean(axis=1), s.max(axis=1), (numpy.abs(t) < 0.5).all(axis=2).mean(axis=1)))

def stop_policy_votes(tr, x):
    """Same traversal as the frozen Probe11 forest, retaining the per-tree outputs."""
    z = ((x - tr.mu) / tr.scale).astype(numpy.float32)
    assert numpy.isfinite(z).all()
    i = numpy.broadcast_to(tr.starts, (len(x), tr.n))
    rows = numpy.arange(len(x))[:, None]
    for _ in range(tr.depth):
        i = numpy.where(z[rows, tr.col[i]] > tr.cut[i], tr.right[i], tr.left[i])
    return tr.value[i]

stop_policy_ZERO = (0, 0, 0)

stop_policy_NEIGHBORS = {1: ((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)), 2: ((-2, 0, 0), (2, 0, 0), (0, -2, 0), (0, 2, 0), (0, 0, -2), (0, 0, 2))}

class stop_policy_StopPolicy(efficient_Efficient):

    def __init__(self, io, mode, limit, forest=None, threshold=0.999, record=False):
        super().__init__(io, mode, limit)
        assert not self.axis, 'This adapter requires a single paid return jump'
        self.forest, self.threshold, self.record = (forest, threshold, record)
        self.channels = {}
        self.high = []
        self.runner = -float('inf')
        self.reg = None
        self.n_est = 0
        self.rows = []
        self.early = False
        self.checks = 0

    def estimate(self, p):
        if hasattr(self.io, 'prediction_stats'):
            values = self.io.prediction_stats(p)
        else:
            tr = self.io.tr
            x = fit_design(self.io.frames[p], self.io.frames[control_add(p, (1, 0, 0))], self.io.frames[control_add(p, (-1, 0, 0))], tr.ids, tr.log)
            values = stop_policy_diagnostics(stop_policy_votes(tr, x[None]))[0]
        self.reg = (p, *map(float, values))
        self.n_est += 1
        return values[:3]

    def features(self, kind):
        b = self.best
        top = self.seen[b]
        u, v = self.channels[b]
        a0, b0 = self.channels[stop_policy_ZERO]
        a1, b1 = self.channels[self.current]
        ids = [control_add(b, d) for d in stop_policy_NEIGHBORS[1]]
        gaps = [top - self.seen[q] if q in self.seen else -1.0 for q in ids]
        known = [x for x in gaps if x >= 0]
        pairs = [(x, y) for x, y in zip(gaps[::2], gaps[1::2]) if min(x, y) >= 0]
        if self.reg is None:
            reg = (0,) * 8
        else:
            p, z, x, y, s, ms, fraction = self.reg
            m = (z, x, y)
            reg = (1, int(p == b), sum(map(abs, m)), max(map(abs, m)), s, ms, fraction, sum((abs(p[i] + m[i] - b[i]) for i in range(3))))
        return (self.used, self.used - self.when, int(b == self.current), top - self.runner, top - self.high[0], top - self.seen[self.current], top - self.high[max(0, self.used - 4)], top - self.high[max(0, self.used - 7)], len(known), len(pairs), min(known, default=0), sum(known) / max(len(known), 1), max(known, default=0), min((min(x, y) for x, y in pairs), default=0), max((abs(x - y) for x, y in pairs), default=0), u - a0, v - b0, u - a1, v - b1, *reg, self.n_est, int(kind in ('check', 'extra')), int(kind == 'extra'), *gaps, *(u - self.channels[q][0] if q in self.channels else -10 for q in ids), *(v - self.channels[q][1] if q in self.channels else -10 for q in ids))

    def read(self, pos, kind):
        if kind != 'return' and self.used >= 3 and (self.free >= 2):
            x = self.features(kind)
            self.checks += 1
            if self.record:
                self.rows.append((self.used, self.best, self.used + int(self.best != self.current), x))
            if self.forest is not None and self.forest.score(x) >= self.threshold:
                self.early = True
                raise efficient_BudgetStop
        a, b = self.io.measure(pos, kind)
        self.used += 1
        self.current, self.last = (pos, a)
        u, v = (math.log(max(a, 1e-08)), math.log(max(b, 1e-08)))
        self.channels[pos] = (u, v)
        self.seen[pos] = u + v
        if self.best is None or u + v > self.seen[self.best]:
            if self.best is not None:
                self.runner = self.seen[self.best]
            self.best = pos
            self.when = self.used
        elif pos != self.best:
            self.runner = max(self.runner, u + v)
        self.high.append(self.seen[self.best])
        return a

future_policy_LOG20 = 0.1823215567939546

def future_policy_sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])

future_policy_AXES = ((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1))

future_policy_INDEX = {(-1, 0, 0): 0, (1, 0, 0): 1, (0, -1, 0): 2, (0, 1, 0): 3, (0, 0, -1): 4, (0, 0, 1): 5, (-1, -1, 0): 6, (-1, 1, 0): 7, (1, -1, 0): 8, (1, 1, 0): 9, (-1, 0, -1): 10, (-1, 0, 1): 11, (1, 0, -1): 12, (1, 0, 1): 13, (0, -1, -1): 14, (0, -1, 1): 15, (0, 1, -1): 16, (0, 1, 1): 17, (-1, -1, -1): 18, (-1, -1, 1): 19, (-1, 1, -1): 20, (-1, 1, 1): 21, (1, -1, -1): 22, (1, -1, 1): 23, (1, 1, -1): 24, (1, 1, 1): 25}

future_policy_DIAG = ((-1, -1, 0), (-1, 1, 0), (1, -1, 0), (1, 1, 0), (-1, 0, -1), (-1, 0, 1), (1, 0, -1), (1, 0, 1), (0, -1, -1), (0, -1, 1), (0, 1, -1), (0, 1, 1), (-1, -1, -1), (-1, -1, 1), (-1, 1, -1), (-1, 1, 1), (1, -1, -1), (1, -1, 1), (1, 1, -1), (1, 1, 1))

future_policy_FEATURES = ['frames', 'since_best', 'at_best', 'gap_runner_up', 'best_gain', 'latest_drop', 'gain_3', 'gain_6', 'neighbors_measured', 'pairs_complete', 'min_drop', 'mean_drop', 'max_drop', 'min_pair_drop', 'max_pair_asym', 'u1_gain', 'u2_gain', 'u1_drop', 'u2_drop', 'regressor_available', 'prediction_at_best', 'prediction_l1', 'prediction_max', 'prediction_sigma_mean', 'prediction_sigma_max', 'stationary_votes', 'predicted_distance_to_best', 'n_estimates', 'in_local_search', 'in_extended_search', 'gap_z-', 'gap_z+', 'gap_x-', 'gap_x+', 'gap_y-', 'gap_y+', 'u1_z-', 'u1_z+', 'u1_x-', 'u1_x+', 'u1_y-', 'u1_y+', 'u2_z-', 'u2_z+', 'u2_x-', 'u2_x+', 'u2_y-', 'u2_y+', 'remaining', 'long', 'probe', 'correction', 'last_improvement', 'best_z', 'best_x', 'best_y', 'planned_z', 'planned_x', 'planned_y', 'planned_utility', 'best_axis', 'best_diagonal', 'axis_margin', 'diag_margin', 'planned_at_best', 'radial', 'known_neighbors', 'rank_0', 'rank_1', 'rank_2', 'rank_3', 'rank_4', 'rank_5', 'axis1_available', 'axis1_dz', 'axis1_dx', 'axis1_dy', 'axis1_score', 'axis1_opposite_drop', 'axis1_aligned', 'axis2_available', 'axis2_dz', 'axis2_dx', 'axis2_dy', 'axis2_score', 'axis2_opposite_drop', 'axis2_aligned', 'diagonal_available', 'diagonal_dz', 'diagonal_dx', 'diagonal_dy', 'diagonal_score', 'diagonal_opposite_drop', 'diagonal_aligned', 'stride_available', 'stride_dz', 'stride_dx', 'stride_dy', 'stride_score', 'stride_opposite_drop', 'stride_aligned']

future_policy_ZERO = (0, 0, 0)

move3_ZERO = (0, 0, 0)

def move3_rounded(p, cap):
    if sum(map(abs, p)) <= 1:
        return move3_ZERO
    return tuple((max(-cap, min(cap, math.floor(float(x) + 0.5))) for x in p))

class future_policy_Future(stop_policy_StopPolicy):

    def __init__(self, io, limit, gate, move, rank, force=None, probe=True):
        self.long = limit == 50
        super().__init__(io, 'leaprank' if self.long else 'leapsmart', limit, gate, 0.8)
        self.model, self.ranker = (move, rank)
        self.force, self.probe = (force, probe)
        self.choices = []
        self.changes = []
        self.special = set()
        self.start_local = None
        self.theta = future_policy_LOG20 if self.long else 0.0

    def proposal(self, target, kind):
        p = self.best
        offset = future_policy_sub(target, p)
        measured = tuple((d for d in future_policy_AXES if control_add(p, d) in self.seen))
        val = self.ranker.score(self.io, p, measured)

        def utility(d):
            return float(val[future_policy_INDEX[d]]) if d in future_policy_INDEX else -1.0
        axes = sorted([d for d in future_policy_AXES if d not in measured], key=utility, reverse=True)
        diag = None
        if p not in self.special:
            diag = max((d for d in future_policy_DIAG if control_add(p, d) not in self.seen), key=utility, default=None)
        a = axes[0] if axes else None
        b = axes[1] if len(axes) > 1 else None
        stride = tuple((2 * i for i in a)) if a and utility(a) > 0.28 and (p not in self.special) else None
        options = []
        for d in (a, b, diag, stride):
            options.append(d if d and d != offset and (control_add(p, d) not in self.seen) else None)
        if not any(options):
            return None
        prev = self.high[-2] if self.used > 1 else self.high[-1]
        x = [*self.features(kind), self.free, int(self.long), int(kind == 'probe'), int(kind == 'correction'), self.high[-1] - prev, *p, *offset, utility(offset), utility(a), utility(diag), utility(a) - utility(b), utility(diag) - utility(a), int(p == self.current), sum((abs(i) for i in offset)), len(measured), *(float(q) for q in val[:6])]
        for j, d in enumerate(options):
            if d is None:
                x.extend((0, 0, 0, 0, -1.0, -1.0, 0))
                continue
            u = a if j == 3 else d
            opp = future_policy_sub(p, u)
            x.extend((1, *d, utility(u), self.seen[p] - self.seen[opp] if opp in self.seen else -1.0, sum((i * k for i, k in zip(d, self.step)))))
        assert len(x) == len(future_policy_FEATURES)
        return (x, options, kind)

    def acquire_next(self, target, kind):
        if target in self.seen:
            return False
        if self.free < 2:
            raise efficient_BudgetStop
        pick = None
        if self.force is not None:
            if self.used == self.force[0]:
                pick = self.force[1]
        elif self.probe:
            req = self.proposal(target, kind)
            if req is not None:
                self.choices.append(self.used)
                j = (yield req)
                if j >= 0:
                    pick = req[1][j]
                    assert pick is not None
        if pick is not None:
            target = control_add(self.best, pick)
            assert target not in self.seen
            if sum(map(abs, pick)) > 1:
                self.special.add(self.best)
            self.changes.append(self.used)
        self.visit(target, kind)
        return pick is not None

    def navigate_after_jump(self):
        if self.step == future_policy_ZERO or not self.long:
            return
        center = self.step
        centers = {future_policy_ZERO}
        for _ in range(7):
            if center in centers:
                break
            centers.add(center)
            for d in future_policy_AXES[:2][::-1]:
                if (yield from self.acquire_next(control_add(center, d), 'probe')):
                    return
            step = move3_rounded(tuple(map(float, self.estimate(center))), 3)
            if step == future_policy_ZERO:
                break
            center = control_add(center, step)
            if (yield from self.acquire_next(center, 'correction')):
                return

    def refine_moves(self):
        self.start_local = self.used
        while self.free > 1:
            p = self.best
            extra_attempted = p in self.special
            restart = False
            while self.free > 1:
                measured = tuple((d for d in future_policy_AXES if control_add(p, d) in self.seen))
                options = [d for d in future_policy_AXES if d not in measured]
                if not options:
                    break
                selected = options[0]
                if len(options) >= 2:
                    val = self.ranker.score(self.io, p, measured)
                    selected = max(options, key=lambda d: val[future_policy_INDEX[d]])
                    if not self.long and (not extra_attempted):
                        diag = [d for d in future_policy_DIAG if control_add(p, d) not in self.seen]
                        if diag:
                            best_diag = max(diag, key=lambda d: val[future_policy_INDEX[d]])
                            if val[future_policy_INDEX[best_diag]] > max(0.55, val[future_policy_INDEX[selected]] + 0.08):
                                selected = best_diag
                                extra_attempted = True
                                self.special.add(p)
                if (yield from self.acquire_next(control_add(p, selected), 'check')):
                    restart = True
                    break
                if self.seen[self.best] - self.seen[p] > self.theta:
                    break
            if restart or self.best != p:
                continue
            if self.free <= 1:
                break
            for d in self.extras(p):
                if (yield from self.acquire_next(control_add(p, d), 'extra')):
                    restart = True
                    break
                if self.best != p:
                    break
            if not restart and self.best == p:
                break

joint_policy_STATE = ['frames', 'since_best', 'at_best', 'gap_runner_up', 'best_gain', 'latest_drop', 'gain_3', 'gain_6', 'neighbors_measured', 'pairs_complete', 'min_drop', 'mean_drop', 'max_drop', 'min_pair_drop', 'max_pair_asym', 'u1_gain', 'u2_gain', 'u1_drop', 'u2_drop', 'regressor_available', 'prediction_at_best', 'prediction_l1', 'prediction_max', 'prediction_sigma_mean', 'prediction_sigma_max', 'stationary_votes', 'predicted_distance_to_best', 'n_estimates', 'in_local_search', 'in_extended_search', 'gap_z-', 'gap_z+', 'gap_x-', 'gap_x+', 'gap_y-', 'gap_y+', 'u1_z-', 'u1_z+', 'u1_x-', 'u1_x+', 'u1_y-', 'u1_y+', 'u2_z-', 'u2_z+', 'u2_x-', 'u2_x+', 'u2_y-', 'u2_y+', 'remaining', 'long', 'probe', 'correction', 'last_improvement', 'best_z', 'best_x', 'best_y', 'planned_z', 'planned_x', 'planned_y', 'planned_utility', 'best_axis', 'best_diagonal', 'axis_margin', 'diag_margin', 'planned_at_best', 'radial', 'known_neighbors', 'rank_0', 'rank_1', 'rank_2', 'rank_3', 'rank_4', 'rank_5', 'axis1_available', 'axis1_dz', 'axis1_dx', 'axis1_dy', 'axis1_score', 'axis1_opposite_drop', 'axis1_aligned', 'axis2_available', 'axis2_dz', 'axis2_dx', 'axis2_dy', 'axis2_score', 'axis2_opposite_drop', 'axis2_aligned', 'diagonal_available', 'diagonal_dz', 'diagonal_dx', 'diagonal_dy', 'diagonal_score', 'diagonal_opposite_drop', 'diagonal_aligned', 'stride_available', 'stride_dz', 'stride_dx', 'stride_dy', 'stride_score', 'stride_opposite_drop', 'stride_aligned']

class joint_policy_Agent(future_policy_Future):

    def proposal(self, target, kind):
        q = super().proposal(target, kind)
        if q is not None:
            return q
        x = [*self.features(kind), self.free, 0, 0, 0, self.high[-1] - self.high[-2], *self.best, *future_policy_sub(target, self.best)]
        x.extend([0.0] * (len(joint_policy_STATE) - len(x)))
        return (x, [None] * 4, kind)

def rerank_choose_return(original, seen, frames, weight=0.25):
    """Use only the measured frame dictionary, indexed by relative positions."""
    if not weight:
        return original
    scores = {}
    for pos, score in seen.items():
        grad = float(frames[pos][2])
        if not math.isfinite(grad) or grad <= 0:
            return original
        scores[pos] = score + weight * math.log(grad)
    winner = max(scores, key=scores.get)
    return winner if scores[winner] > scores[original] else original

class rerank_ReturnAgent(joint_policy_Agent):

    def back(self, target):
        if self.current != target:
            self.best = target = rerank_choose_return(target, self.seen, self.io.frames)
        super().back(target)

class gate_Early(gate_StopMixin, rerank_ReturnAgent):
    pass

agent_RULES = ((4, 0.5, 0.5, 0.4, 0.2), (6, 0.05, 0.1, 0.0, 0.0), (6, 0.1, 0.0, 0.0, 0.0))

class agent_Guided(gate_Early):

    def proposal(self, target, kind):
        self.planned = target
        return super().proposal(target, kind)

    def init(self, i, modes):
        self.i = i
        self.modes = list(modes)
        self.rules = agent_RULES
        self.cut = 0
        self.redirects = []
        self.new_stop = 0
        return self

def policy_bo_prepare(io, ctrl, i, modes, score, model=None):
    a = agent_Guided(io, 20, None, model, ctrl.models[2]).init(i, modes)
    a.state = {}
    a.node = None
    a.bo = []
    a.image_score = score
    return a

def joint_policy_advance(a, g, j):
    if j is None:
        return next(g)
    if j < 2:
        a.early = True
        if j == 1:
            a.back(a.best)
        a.io.stop()
        raise StopIteration
    return g.send(j - 3)

class control_Done(Exception):
    pass

def agent_update(agents, reg, cache):
    missing = []
    keys = []
    waiting = []
    for a in agents:
        io = a.io
        for n in range(len(io.estimates) + 1, len(io.positions) + 1):
            ps = io.positions[:n]
            key = (a.i, tuple(ps))
            waiting.append((io, key))
            if key not in cache:
                missing.append(position_encode(ps, io.values[:n]))
                keys.append(key)
    if missing:
        cache.update(zip(keys, agent_infer(reg, missing), strict=True))
    for io, key in waiting:
        io.estimates.append(cache[key])

future_policy_EXIT_COST = 0.5

def future_policy_choose(rule, values, request, changed):
    x, options, kind = request
    if rule == 'base' or (rule == 'single' and changed):
        return -1
    if rule == 'local' and kind in ('probe', 'correction'):
        return -1
    if rule == 'greedy':
        if kind in ('probe', 'correction'):
            return -1
        best = max(range(3), key=lambda j: x[73 + 7 * j + 4] if options[j] is not None else -1.0)
        return best if options[best] is not None and x[73 + 7 * best + 4] > max(0.08, x[59] + 0.03) else -1
    price = float(rule.split('_')[1]) if rule.startswith('value_') else 0.01
    margin = 0.0005
    best = -1
    for j, d in enumerate(options):
        if d is None or (rule == 'axes' and j > 1):
            continue
        gain, saved, exits = values[j]
        if rule == 'guard' and (gain < 0 or exits > 0 or saved < 0.12):
            continue
        score = gain + price * saved - future_policy_EXIT_COST * exits
        if score > margin:
            best = j
            margin = score
    return best

def fine_policy_scores(forest, weights, ids):
    old = forest.prob[ids].mean(axis=1)
    gain = weights[0][ids].mean(axis=1)
    saved = weights[1][ids].mean(axis=1)
    return (old, gain / numpy.maximum(saved, 0.25))

def fine_policy_leaves(forest, x):
    x = numpy.atleast_2d(x).astype('f4', copy=False)
    rows = numpy.arange(len(x))[:, None]
    idx = numpy.broadcast_to(forest.roots, (len(x), len(forest.roots)))
    for _ in range(forest.depth):
        idx = numpy.where(x[rows, forest.cols[idx]] > forest.cut[idx], forest.right[idx], forest.left[idx])
    return idx

def guard_fine_guarded(config, x, old, q):
    n, factor, t = config[:3]
    measured = x[:, 30:36] >= 0
    full = x[:, 8] == 6
    allowed = full.copy() if n == 6 else full | (x[:, 8] >= n) & (x[:, 10] >= math.log(factor)) & measured.reshape(-1, 3, 2).any(axis=2).all(axis=1)
    if len(config) == 4:
        allowed &= ~full
    if t is not None:
        allowed &= q <= t
    return full & (old >= 0.8) | allowed

def guard_fine_guards():
    result = {}
    for n, gap in [(6, 0), (5, 1.2), (4, 1.2), (4, 1.5), (3, 1.5)]:
        for t in (0.02, 0.05, 0.1, None):
            result[f'g{n}_{gap}_{t}'] = (n, gap, t)
            if n < 6:
                result[f'partial{n}_{gap}_{t}'] = (n, gap, t, True)
    return result

def joint_policy_encode(items, s, w):
    stop = numpy.asarray([q[0][:48] for q, here, j, val in items], dtype='f4')
    prob, cost = fine_policy_scores(s, w[0], fine_policy_leaves(s, stop))
    gate = guard_fine_guarded(guard_fine_guards()['partial4_1.2_0.05'], stop, prob, cost)
    return numpy.asarray([[*q[0], *here, a, b, g, j, *val.ravel()] for (q, here, j, val), a, b, g in zip(items, prob, cost, gate, strict=True)], dtype='f4')

def joint_policy_forecast(active, s, w, net, policy):
    vals = net.predict([q[0] for a, q in active])
    items = [(q, a.current, future_policy_choose('value_0.05', v, q, False), v) for (a, q), v in zip(active, vals, strict=True)]
    x = joint_policy_encode(items, s, w)
    preds = policy.predict(x)
    return [(q, j + 3, bool(row[106]), y) for (q, here, j, val), row, y in zip(items, x, preds, strict=True)]

joint_full_EXTRA = {'six_gap06': (-0.005, 0.06, 0.0), 'six_gap07': (-0.005, 0.07, 0.0), 'six_gap08': (-0.005, 0.08, 0.0), 'six_gap09': (-0.005, 0.09, 0.0)}

joint_policy_PARAMETERS = {'joint': (0.01, 0.012, 0.04, 2), 'free': (0.01, 0.0, 0.0, 0), 'fast': (0.025, 0.01, 0.04, 2), 'strict': (0.005, 0.024, 0.06, 3), 'balanced': (0.008, 0.015, 0.07, 3), 'four': (0.01, 0.012, 0.05, 4), 'near': (0.005, 0.012, 0.12, 3), 'stop_only': (0.01, 0.012, 99.0, 2), 'move_only': (0.01, 0.012, 0.04, 2)}

def joint_policy_decide(name, info):
    q, anchor, gate, y = info
    x, options, _ = q
    old = int(not x[2]) if gate else anchor
    if name == 'base':
        return old
    price, stop_margin, move_margin, minimum = joint_policy_PARAMETERS[name]
    if name == 'move_only' and gate:
        return old
    best, choice = (0.0, anchor)
    for i, (gain, saved, exit_) in enumerate(y):
        if i == anchor:
            continue
        if i < 2:
            if name == 'move_only' or (i == 1 and x[2]):
                continue
            if not gate and x[8] < minimum:
                continue
            margin = -stop_margin if gate and i == old else stop_margin
        else:
            if i >= 3 and options[i - 3] is None:
                continue
            if name == 'stop_only':
                continue
            margin = move_margin
        score = gain + price * saved - 0.5 * exit_ - margin
        if score > best:
            best, choice = (score, i)
    return choice

def joint_full_blocked(y):
    out = y.copy()
    out[:2, 0] = -10.0
    return out

def joint_full_full_select(info, constraints):
    q, anchor, gate, y = info
    if gate:
        return joint_policy_decide('base', info)
    x = q[0]
    minimum, gap, frames = constraints
    if x[8] != 6 or x[3] < gap:
        return joint_policy_decide('strict', (q, anchor, gate, joint_full_blocked(y)))
    mask = (y[:2, 0] < minimum) | (y[:2, 1] < frames)
    if not mask.any():
        return joint_policy_decide('strict', info)
    values = y.copy()
    values[:2, 0][mask] = -10.0
    return joint_policy_decide('strict', (q, anchor, gate, values))

joint_full_FULL = {'six': (-1.0, 0.0, 0.0), 'six_zero': (0.0, 0.0, 0.0), 'six_001': (-0.001, 0.0, 0.0), 'six_003': (-0.003, 0.0, 0.0), 'six_005': (-0.005, 0.0, 0.0), 'six_01': (-0.01, 0.0, 0.0), 'six_gap02': (-0.005, 0.02, 0.0), 'six_gap05': (-0.005, 0.05, 0.0), 'six_gap10': (-0.005, 0.1, 0.0), 'six_long': (-0.005, 0.0, 4.0), 'six_steady': (0.0, 0.02, 0.0), 'six_strict': (-0.001, 0.05, 0.0)}

def joint_full_select(name, info):
    if name in joint_full_EXTRA:
        return joint_full_full_select(info, joint_full_EXTRA[name])
    if name not in joint_full_FULL:
        return joint_policy_decide(name, info)
    return joint_full_full_select(info, joint_full_FULL[name])

agent_base_NAME = 'six_gap08'

history_AXES = ((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1))

history_NAMES = ['count', 'since_peak', 'here', 'neighbors', 'axes', 'pairs', 'q_lead', 'g_lead', 'u_lead', 'v_lead', 'q_gain', 'g_gain', 'q_drop', 'g_drop', 'g_range', 'q_range', 'g_variation', 'g_up_count', 'g_rise_last', 'g_rise_3', 'g_rise_6', 'g_since_max', 'q_since_last_3', 'q_since_last_6', 'g_gain_since_peak', 'q_min_neighbor', 'g_min_neighbor', 'distance_from_here', 'distance_from_start', 'z_minus_measured', 'z_minus_dq', 'z_minus_dg', 'z_minus_du', 'z_minus_dv', 'z_plus_measured', 'z_plus_dq', 'z_plus_dg', 'z_plus_du', 'z_plus_dv', 'x_minus_measured', 'x_minus_dq', 'x_minus_dg', 'x_minus_du', 'x_minus_dv', 'x_plus_measured', 'x_plus_dq', 'x_plus_dg', 'x_plus_du', 'x_plus_dv', 'y_minus_measured', 'y_minus_dq', 'y_minus_dg', 'y_minus_du', 'y_minus_dv', 'y_plus_measured', 'y_plus_dq', 'y_plus_dg', 'y_plus_du', 'y_plus_dv', 'lag_0_g_vs_peak', 'lag_0_g_delta', 'lag_0_q_vs_peak', 'lag_0_l1_from_peak', 'lag_1_g_vs_peak', 'lag_1_g_delta', 'lag_1_q_vs_peak', 'lag_1_l1_from_peak', 'lag_2_g_vs_peak', 'lag_2_g_delta', 'lag_2_q_vs_peak', 'lag_2_l1_from_peak', 'lag_3_g_vs_peak', 'lag_3_g_delta', 'lag_3_q_vs_peak', 'lag_3_l1_from_peak', 'lag_4_g_vs_peak', 'lag_4_g_delta', 'lag_4_q_vs_peak', 'lag_4_l1_from_peak', 'lag_5_g_vs_peak', 'lag_5_g_delta', 'lag_5_q_vs_peak', 'lag_5_l1_from_peak', 'lag_6_g_vs_peak', 'lag_6_g_delta', 'lag_6_q_vs_peak', 'lag_6_l1_from_peak', 'lag_7_g_vs_peak', 'lag_7_g_delta', 'lag_7_q_vs_peak', 'lag_7_l1_from_peak', 'lag_8_g_vs_peak', 'lag_8_g_delta', 'lag_8_q_vs_peak', 'lag_8_l1_from_peak', 'lag_9_g_vs_peak', 'lag_9_g_delta', 'lag_9_q_vs_peak', 'lag_9_l1_from_peak', 'lag_10_g_vs_peak', 'lag_10_g_delta', 'lag_10_q_vs_peak', 'lag_10_l1_from_peak', 'lag_11_g_vs_peak', 'lag_11_g_delta', 'lag_11_q_vs_peak', 'lag_11_l1_from_peak', 'lag_12_g_vs_peak', 'lag_12_g_delta', 'lag_12_q_vs_peak', 'lag_12_l1_from_peak', 'lag_13_g_vs_peak', 'lag_13_g_delta', 'lag_13_q_vs_peak', 'lag_13_l1_from_peak', 'lag_14_g_vs_peak', 'lag_14_g_delta', 'lag_14_q_vs_peak', 'lag_14_l1_from_peak', 'lag_15_g_vs_peak', 'lag_15_g_delta', 'lag_15_q_vs_peak', 'lag_15_l1_from_peak', 'lag_16_g_vs_peak', 'lag_16_g_delta', 'lag_16_q_vs_peak', 'lag_16_l1_from_peak', 'lag_17_g_vs_peak', 'lag_17_g_delta', 'lag_17_q_vs_peak', 'lag_17_l1_from_peak']

def history_vec(points, values):
    n = len(points)
    inventory_require(4 <= n <= 18 and len(values) == n, 'Illegal prefix')
    peak = max(range(n), key=lambda j: values[j][0])
    p = points[peak]
    q, g, u, w = values[peak]
    qs, gs, us, ws = zip(*values)
    lookup = dict(zip(points, values))
    neigh = [lookup.get(control_add(p, d)) for d in history_AXES]
    known = [t for t in neigh if t is not None]
    axes = sum((bool(a or b) for a, b in zip(neigh[::2], neigh[1::2])))
    pairs = len(known) - axes
    gaps = [z[peak] - max(z[:peak] + z[peak + 1:]) for z in (qs, gs, us, ws)]
    dist = [abs(a - p[0]) + abs(b - p[1]) + abs(c - p[2]) for a, b, c in points]
    changes = [0.0] + [b - a for a, b in zip(gs, gs[1:])]
    vec = [n, n - 1 - peak, int(peak == n - 1), len(known), axes, pairs, *gaps, q - qs[0], g - gs[0], q - qs[-1], g - gs[-1], max(gs) - min(gs), q - min(qs), sum(map(abs, changes)), sum((x > 0 for x in changes)), changes[-1], gs[-1] - gs[-4], gs[-1] - gs[max(0, n - 7)], n - 1 - gs.index(max(gs)), q - max(qs[:-3]), q - max(qs[:max(1, n - 6)]), max(gs[peak:]) - g, min((q - t[0] for t in known), default=0), min((g - t[1] for t in known), default=0), dist[-1], dist[0]]
    for t in neigh:
        vec.extend([1, q - t[0], g - t[1], u - t[2], w - t[3]] if t else [0] * 5)
    for i in range(n - 1, -1, -1):
        vec.extend([gs[i] - g, changes[i], qs[i] - q, dist[i]])
    vec.extend([0.0] * (4 * (18 - n)))
    inventory_require(len(vec) == len(history_NAMES), 'Feature layout')
    return (p, vec)

def history_bucket(row):
    if row[4] != 3 or row[3] < 4:
        return -1
    return (int(row[3]) - 4) * 2 + int(min(row[7:10]) >= 0)

agent_ZERO = (0, 0, 0)

def agent_choices(batch, ctrl):
    _, s, _, w, _, net, policy = ctrl.models
    joint = joint_policy_forecast([(a, q) for a, g, q in batch], s, w, net, policy)
    actions = [joint_full_select(agent_base_NAME, t) for t in joint]
    extra = {}
    queries = []
    pending = []
    for k, ((a, g, q), j) in enumerate(zip(batch, actions, strict=True)):
        if j < 2 or a.used < 4 or q[2] not in ('check', 'extra'):
            continue
        io = a.io
        inventory_require(len(io.estimates) == a.used == len(io.frames), 'Not a fresh decision')
        p, delta, support, long_ok, _ = io.estimates[-1]
        seen = dict(zip(io.positions, io.values))
        ev = gate_evidence(seen)
        if gate_accept(ev, a.rules, seen):
            continue
        entry = extra[k] = [None, None, None, None]
        if ev and ev[1] >= 4:
            anchor, x = history_vec(io.positions, [t[:4] for t in io.values])
            inventory_require(anchor == p, 'Peak')
            group = history_bucket(x)
            if group >= 0 and group % 2:
                queries.append(x)
                pending.append((entry, p, group))
            if delta == agent_ZERO and support >= 0.95 and (min(x[7:9]) >= 0):
                entry[1] = p
                if ev[1] >= 5 and support == 1 and (x[9] >= 0):
                    entry[2] = p
        if delta != agent_ZERO and len(a.redirects) < 3:
            dest = control_add(p, tuple((max(-2, min(2, t)) for t in delta)))
            intended = a.planned if j == 2 else control_add(a.best, q[1][j - 3])
            if dest not in a.seen and dest != intended:
                entry[3] = (dest, support, long_ok)
    if queries:
        raw, cal = ctrl.predictor.predict(queries)
        allowed = ctrl.predictor.allowed(raw, cal, numpy.array([t[2] for t in pending]))
        for (entry, p, _), ok in zip(pending, allowed, strict=True):
            if ok:
                entry[0] = p
    for k, ((a, g, q), j) in enumerate(zip(batch, actions, strict=True)):
        yield (a, g, q, j, extra.get(k))

def stable_stable_choices(batch, ctrl):
    for a, g, q, j, entry in agent_choices(batch, ctrl):
        if entry and entry[3]:
            u, v = a.io.estimates[-2:]
            if control_add(u[0], u[1]) != control_add(v[0], v[1]):
                entry[3] = None
        yield (a, g, q, j, entry)

optimum_AXES = ((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1))

optimum_NAMES = ['count', 'since_peak', 'here', 'neighbors', 'axes', 'pairs', 'q_lead', 'g_lead', 'u_lead', 'v_lead', 'q_gain', 'g_gain', 'q_drop', 'g_drop', 'g_range', 'q_range', 'g_variation', 'g_up_count', 'g_rise_last', 'g_rise_3', 'g_rise_6', 'g_since_max', 'q_since_last_3', 'q_since_last_6', 'g_gain_since_peak', 'q_min_neighbor', 'g_min_neighbor', 'distance_from_here', 'distance_from_start', 'z_minus_measured', 'z_minus_dq', 'z_minus_dg', 'z_minus_du', 'z_minus_dv', 'z_plus_measured', 'z_plus_dq', 'z_plus_dg', 'z_plus_du', 'z_plus_dv', 'x_minus_measured', 'x_minus_dq', 'x_minus_dg', 'x_minus_du', 'x_minus_dv', 'x_plus_measured', 'x_plus_dq', 'x_plus_dg', 'x_plus_du', 'x_plus_dv', 'y_minus_measured', 'y_minus_dq', 'y_minus_dg', 'y_minus_du', 'y_minus_dv', 'y_plus_measured', 'y_plus_dq', 'y_plus_dg', 'y_plus_du', 'y_plus_dv', 'peak_shape_coherence', 'peak_shape_cos2', 'peak_shape_sin2', 'peak_shape_anisotropy', 'peak_shape_log_high_mid', 'peak_shape_centroid', 'peak_shape_lap_vs_g', 'peak_shape_min_vs_max', 'peak_shape_b0_vs_b1', 'peak_shape_b0_vs_b2', 'vs_start_lap', 'vs_start_tv', 'vs_start_eig_min', 'vs_start_eig_max', 'vs_start_log_band0', 'vs_start_log_band1', 'vs_start_log_band2', 'vs_start_log_band3', 'vs_start_coherence', 'vs_start_cos2', 'vs_start_sin2', 'vs_start_anisotropy', 'vs_start_log_high_mid', 'vs_start_centroid', 'vs_start_lap_vs_g', 'vs_start_min_vs_max', 'vs_start_b0_vs_b1', 'vs_start_b0_vs_b2', 'vs_runner_lap', 'vs_runner_tv', 'vs_runner_eig_min', 'vs_runner_eig_max', 'vs_runner_log_band0', 'vs_runner_log_band1', 'vs_runner_log_band2', 'vs_runner_log_band3', 'vs_runner_coherence', 'vs_runner_cos2', 'vs_runner_sin2', 'vs_runner_anisotropy', 'vs_runner_log_high_mid', 'vs_runner_centroid', 'vs_runner_lap_vs_g', 'vs_runner_min_vs_max', 'vs_runner_b0_vs_b1', 'vs_runner_b0_vs_b2', 'min_lead_lap', 'min_lead_tv', 'min_lead_eig_min', 'min_lead_eig_max', 'min_lead_log_band0', 'min_lead_log_band1', 'min_lead_log_band2', 'min_lead_log_band3', 'min_lead_coherence', 'min_lead_cos2', 'min_lead_sin2', 'min_lead_anisotropy', 'min_lead_log_high_mid', 'min_lead_centroid', 'min_lead_lap_vs_g', 'min_lead_min_vs_max', 'min_lead_b0_vs_b1', 'min_lead_b0_vs_b2', 'z_q_bal', 'z_g_bal', 'z_q_min', 'z_g_min', 'z_q_max', 'z_g_max', 'x_q_bal', 'x_g_bal', 'x_q_min', 'x_g_min', 'x_q_max', 'x_g_max', 'y_q_bal', 'y_g_bal', 'y_q_min', 'y_g_min', 'y_q_max', 'y_g_max', 'lag_0_z', 'lag_0_x', 'lag_0_y', 'lag_0_q', 'lag_0_g', 'lag_0_u', 'lag_0_v', 'lag_1_z', 'lag_1_x', 'lag_1_y', 'lag_1_q', 'lag_1_g', 'lag_1_u', 'lag_1_v', 'lag_2_z', 'lag_2_x', 'lag_2_y', 'lag_2_q', 'lag_2_g', 'lag_2_u', 'lag_2_v', 'lag_3_z', 'lag_3_x', 'lag_3_y', 'lag_3_q', 'lag_3_g', 'lag_3_u', 'lag_3_v', 'lag_4_z', 'lag_4_x', 'lag_4_y', 'lag_4_q', 'lag_4_g', 'lag_4_u', 'lag_4_v', 'lag_5_z', 'lag_5_x', 'lag_5_y', 'lag_5_q', 'lag_5_g', 'lag_5_u', 'lag_5_v', 'lag_6_z', 'lag_6_x', 'lag_6_y', 'lag_6_q', 'lag_6_g', 'lag_6_u', 'lag_6_v', 'lag_7_z', 'lag_7_x', 'lag_7_y', 'lag_7_q', 'lag_7_g', 'lag_7_u', 'lag_7_v', 'lag_8_z', 'lag_8_x', 'lag_8_y', 'lag_8_q', 'lag_8_g', 'lag_8_u', 'lag_8_v', 'lag_9_z', 'lag_9_x', 'lag_9_y', 'lag_9_q', 'lag_9_g', 'lag_9_u', 'lag_9_v', 'lag_10_z', 'lag_10_x', 'lag_10_y', 'lag_10_q', 'lag_10_g', 'lag_10_u', 'lag_10_v', 'lag_11_z', 'lag_11_x', 'lag_11_y', 'lag_11_q', 'lag_11_g', 'lag_11_u', 'lag_11_v', 'lag_12_z', 'lag_12_x', 'lag_12_y', 'lag_12_q', 'lag_12_g', 'lag_12_u', 'lag_12_v', 'lag_13_z', 'lag_13_x', 'lag_13_y', 'lag_13_q', 'lag_13_g', 'lag_13_u', 'lag_13_v', 'lag_14_z', 'lag_14_x', 'lag_14_y', 'lag_14_q', 'lag_14_g', 'lag_14_u', 'lag_14_v', 'lag_15_z', 'lag_15_x', 'lag_15_y', 'lag_15_q', 'lag_15_g', 'lag_15_u', 'lag_15_v', 'lag_16_z', 'lag_16_x', 'lag_16_y', 'lag_16_q', 'lag_16_g', 'lag_16_u', 'lag_16_v', 'lag_17_z', 'lag_17_x', 'lag_17_y', 'lag_17_q', 'lag_17_g', 'lag_17_u', 'lag_17_v']

def optimum_encode(points, values):
    p, stats = history_vec(points, [w[:4] for w in values])
    x = stats[:59]
    lookup = dict(zip(points, values))
    b = lookup[p]
    other = [w for a, w in lookup.items() if a != p]
    runner = max(other, key=lambda t: t[0])
    x.extend(b[12:])
    for w in (values[0], runner):
        x.extend((u - v for u, v in zip(b[4:], w[4:])))
    x.extend((u - max(col) for u, col in zip(b[4:], zip(*(w[4:] for w in other)))))
    for k in (0, 2, 4):
        adj = [lookup[control_add(p, d)] for d in optimum_AXES[k:k + 2] if control_add(p, d) in lookup]
        gaps = [[b[j] - w[j] for w in adj] for j in (0, 1)]
        x.extend((abs(g[0] - g[1]) if len(g) == 2 else 0.0 for g in gaps))
        for f in (min, max):
            x.extend((f(g, default=0.0) for g in gaps))
    for t, w in zip(reversed(points), reversed(values)):
        x.extend((t[0] - p[0], t[1] - p[1], t[2] - p[2], w[0] - b[0], w[1] - b[1], w[2] - b[2], w[3] - b[3]))
    x.extend([0.0] * (7 * (18 - len(points))))
    inventory_require(len(x) == len(optimum_NAMES), 'Schema mismatch')
    return (p, x)

def agent_action(name, entry):
    if not entry:
        return None
    prior, confirm, strict, move = entry
    if prior is not None:
        return ('prior', prior)
    hold = strict if name == 'strict' else confirm if name in ('confirm', 'combined') else None
    if hold is not None:
        return ('stop', hold)
    if move:
        dest, support, long_ok = move
        if name == 'repeat' or (name == 'long_only' and long_ok) or (name in ('confident', 'combined') and support >= 0.5):
            return ('jump', dest)
    return None

def policy_verify_decide(ctrl, a, q, j, entry, px, score):
    chosen = agent_action('confident', entry)
    choices = {}
    s = a.state
    if entry is not None and entry[0] is None:
        p, x = px
        assert a.used == len(a.io.frames)
        group = optimum_groups(x[None])[0]
        limit = ctrl.minima[group] if group >= 0 else -1
        risk = 2 * score[1] + score[2]
        same = (a.used - 1, p)
        hit = risk <= 0.5 * limit
        wide = risk <= 0.75 * limit
        twice = wide and s.get('wide') == same
        stop = hit and s.get('hit') == same
        if not stop and twice:
            stop = a.image_score(p) - max((a.image_score(u) for u in a.io.frames if u != p)) > ctrl.old_margin
        if not stop and (wide or (x[4] == 3 and risk < limit)):
            ctrl.mode = 'both'
            ctrl.last = s.setdefault('last', {})
            ctrl.first = {}
            ctrl.gp_cut = 0
            flags, _ = ctrl.decision(a.io, p, x, bool(wide), bool(twice))
            stop = flags['primary']
        if stop:
            chosen = ('stop', p)
        elif chosen is None and 4 <= a.used <= 18:
            choices = (p, x)
        s['wide'] = (a.used, p) if wide else None
        s['hit'] = (a.used, p) if hit else None
    return (j, chosen, choices)

policy_verify_DIM = 141

policy_unc_DIR = ((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1))

def world_encode(p, f, n):
    i = numpy.arange(len(n))
    t = numpy.arange(p.shape[1])[None]
    use = t < n[:, None]
    peak = numpy.where(use, f[:, :, 0], -numpy.inf).argmax(1)
    lead = p[i, peak]
    b = f[i, peak]
    r = (p - lead[:, None]) * use[:, :, None]
    z = (f - b[:, None]) * use[:, :, None]
    dist = (r * r).sum(-1)
    adj = (dist == 1)[:, :, None] & (r != 0)
    near = numpy.stack([adj & (r < 0), adj & (r > 0)], axis=-1).reshape(len(i), -1, 6).transpose(0, 2, 1).astype('f')
    weight = (1.0 / (1 + dist)).astype('f')
    slopes = (r * weight[:, :, None]).astype('f').transpose(0, 2, 1) @ z
    curve = (abs(r) * weight[:, :, None]).astype('f').transpose(0, 2, 1) @ z
    parts = [n, n - 1 - peak, b, r[:, 0], z[:, 0], r[i, n - 1], z[i, n - 1], z.min(1), z.max(1), near.sum(2), near @ z, slopes, curve, (r * weight[:, :, None]).sum(1)]
    return (numpy.concatenate([a.reshape(len(i), -1) for a in parts], 1).astype('f'), lead, b)

tree_X = np.array([[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1], [-2, 0, 0], [-1, -1, 0], [-1, 0, -1], [-1, 0, 1], [-1, 1, 0], [0, -2, 0], [0, -1, -1], [0, -1, 1], [0, 0, -2], [0, 0, 2], [0, 1, -1], [0, 1, 1], [0, 2, 0], [1, -1, 0], [1, 0, -1], [1, 0, 1], [1, 1, 0], [2, 0, 0]],dtype='int32')

def tree_prior(theta):
    return kriging_matern((tree_X[:, None] - tree_X[None]) ** 2, numpy.array(theta)) + numpy.eye(len(tree_X)) * numpy.exp(2 * theta[4])

def tree_belief(theta, p, y):
    center = p[y.argmax()]
    p = p - center
    y = y - y.max()
    table = kriging_lookup(tuple(theta))
    K = table[kriging_grid_code(p[:, None] - p[None])] + numpy.eye(len(p)) * numpy.exp(2 * theta[4])
    codes = kriging_grid_code(p[:, None] - tree_X[None])
    k = table[codes]
    w = numpy.linalg.solve(K, numpy.column_stack([k, numpy.ones(len(p))]))
    r = w[:, -1]
    W = w[:, :-1]
    u = 1 - W.sum(0)
    mu = y @ W + u * (y @ r / r.sum())
    cov = tree_prior(tuple(theta)) - k.T @ W + numpy.outer(u, u) / r.sum()
    known = (codes == len(table) // 2).any(0)
    return (mu, cov, known)

policy_unc_METHODS = ['hybrid', 'calibrated', 'ensemble']

acquisition_ROOT = 2.5066282746310002

def acquisition_envelope(a, b):
    hull = []
    for slope, intercept in sorted(zip(b, a)):
        while hull:
            old, y, left = hull[-1]
            if old == slope:
                hull.pop()
                continue
            cut = (y - intercept) / (slope - old)
            if cut > left:
                break
            hull.pop()
        hull.append((slope, intercept, cut if hull else -numpy.inf))
    gain = 0.0
    for j in range(1, len(hull)):
        slope, _, x = hull[j]
        t = abs(x)
        gain += (slope - hull[j - 1][0]) * (math.exp(-0.5 * t * t) / acquisition_ROOT - t * 0.5 * math.erfc(t / math.sqrt(2)))
    return max(0.0, gain)

def acquisition_scores(mu, cov, ids):
    sub = cov[numpy.ix_(ids, ids)]
    sd = numpy.sqrt(sub.diagonal())
    m = mu[ids]
    z = m / sd
    ei = m * scipy.special.ndtr(z) + sd * numpy.exp(-0.5 * z * z) / acquisition_ROOT
    a = [0.0, *m.tolist()]
    kg = [acquisition_envelope(a, [0.0, *line]) for line in (sub / sd[:, None]).tolist()]
    return (numpy.maximum(ei, 0.0), numpy.asarray(kg))

policy_unc_tree_BITS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576, 2097152, 4194304, 8388608, 16777216]

policy_unc_tree_Z = np.array([[0.11091035840930463, -0.08375769594672197, -0.8041596859989614, -2.152156973707075, 1.211851924859549, -0.4819630916623945, -0.19475656213058412, -0.8827952607688715, -0.583277694449213, -1.0455274159276913, -0.07403175667327891, 0.10986769342382098, -0.257886512137008, 0.5992956320640536, -1.4281201843514357, 0.9088111939869595, -0.9984345675491672, -0.4145439417098055, -0.9017781974178344, -0.5302005179717931, -0.45441891242345855, 0.46161358504494177, 2.4270129877820423, -1.0220786630667467], [-0.13833951484865564, -2.0732988795335467, -0.11148923242772281, 0.16711825661404106, 1.2498065791807011, 1.4623097736880604, 1.326669286634788, 0.22028621255517447, 0.4872049823792624, -0.43111855767543933, 2.338077971689904, -0.3182347165256633, -1.2628658859378161, -0.1368426084228233, 2.179281256316676, 0.6461060028047649, 1.5063544971584482, 1.2249529571977558, 0.3332314673372239, -1.6629220973525722, 1.6520136658606746, -0.6777139570205784, -1.0889979972984851, -1.3690445629517134], [-1.406663496034575, -0.2814976071875446, 0.12218576619663118, -1.2450978338062355, -1.0676955291927106, -0.570124651143281, -0.6954114306590532, -0.8370068232195087, -1.2810449649251092, -0.8086065061287473, -2.3623156745494107, -0.13668488696800418, -0.5457825388420745, 0.15112998722840115, 0.19897790045931285, -1.5431073225307255, 1.1493905343709243, 1.0468750165049752, 0.6122934575041732, -0.7171555649237089, 0.22754796018293946, -0.39857183593107787, 0.8230991934965003, -0.572327080393871], [-1.4256379148446778, -1.0392732962503124, -0.8107816821105243, 0.5615926704081243, -1.0756122299670214, -0.14126461749103075, 0.9891149120827459, -0.3554050072763252, 0.202372405655199, 3.001478513338039, 0.7149599950703844, 1.301608652424981, 0.1569668680000758, -0.28184993161201083, -1.6997081451996707, 0.9112897088613088, -0.08371119892738466, 1.530477868734034, 1.1494649590495218, -0.3420063481875295, -1.053027163941556, -1.0384549341124052, -0.5148813267509482, -0.22362336385199752], [0.35432828785275894, -0.9895896699127322, -1.470080371559622, 1.1536166438109725, -0.7062608545935452, 0.6942158548875719, 0.9548153932906105, 0.8487210584451051, 1.7566899545292058, 0.07935311672656566, 0.17337968691557512, -0.1429392307681529, 1.8242382889675892, 0.21396364008033145, 1.3555886686495253, -0.5330408191152145, 1.0500016165829469, 0.3015199057052805, 2.2187831524024775, 0.28331551257914783, 1.1090823663960256, 0.1561647730995413, -1.1339746721404418, -1.9170326354734932], [-0.6640202201678871, 0.028117157359098335, 1.0245113048016594, -1.138652697524353, -0.6298503543140094, -0.08746384341452464, 2.372071513314317, -0.43189917816783563, 0.19649382724277417, 2.225332747803807, -0.16240443061961074, 1.0621069621241894, -0.43165753380725225, 1.5095657641201907, 1.0428281137561353, 1.349357600886946, 1.0001290335004864, -0.37290551489828844, 0.020652186304574053, 1.1243742124502953, 0.6783311386328283, -2.05242324266074, -1.422673066548543, 0.023637461973029225], [0.5823722875028553, -0.8728119131381196, -0.3610580294086301, -2.935531020342233, 0.98003413802164, -0.13782103021270992, -0.47026674690466913, 0.8707002371304813, 0.45592040752770135, -2.8954060892433517, 0.7436250961984728, -0.4098767035553018, -1.9634720141539885, -0.19990399086724484, 0.21349873978533526, 0.3983656126365491, 1.0950315346699346, 0.4198489419262549, 0.2767001742434985, 0.556352839317828, 0.6982998849051588, 1.461951502378413, 0.200305713241332, 0.7879015403459171], [0.20289544083079095, 1.4307510143050244, 0.6897835395140469, 0.8429399667856662, 0.7745509635716514, -0.65109144662573, -0.920605402527424, 0.8888274335312649, -2.3500952985397365, -0.09511105477821362, 1.3992150408869046, -1.5805202152538271, 0.07428266903052898, -0.6172654490148775, 1.0880307752222236, -1.6252988615823774, -0.5185876057645752, -0.6485469972662403, -0.5483534443785151, 1.0668192263617762, -0.04890519740255019, -0.41041282410053187, 0.5792728201818839, 0.9081648719923716], [0.4361061317611749, 0.4112008228264431, -0.2937742316840846, -0.01733529232168618, 0.5503737626962838, 0.29599958339564636, 1.4821008383918666, -0.2513621650894241, 2.2614444407594383, -0.1429050137197529, -0.4637142232257437, -0.03896901923820495, 0.5977652161398332, -0.46128052056005303, 2.2176851663421044, 0.7989134460313598, 1.2956097096932222, 0.5968014415328259, -0.23320068324459242, -1.5363215528913996, 1.0013634025237081, 1.1474898206174229, -0.5439706754104016, 0.1350208165607444], [0.9423009485576127, -0.4852275421219484, 0.9766920175695111, 0.6935714210098175, -0.15280836649537885, 0.8972985558346467, -0.20142244811499627, -1.3809098624760785, -1.1577559207288484, 1.4501950245786235, -0.2918041678055847, 0.8679173976454975, 2.6143998631641114, -0.03452459114425722, 0.43186395034217034, 1.743120545001921, 0.6866558011228023, 0.7863855279608251, 0.43236005026892327, -1.7175276794398366, -0.8381579797706056, 0.038253810184129176, -0.20297936789786042, -0.4764639195401985], [0.13034816792692844, -0.35595610858174975, 0.8607720582526913, 0.2664829151995301, -0.427241986218281, 1.2469767147110005, 0.08312406286281966, 1.8814641994727888, 0.9724409753391294, -2.245338994561287, 1.0016393909534331, -1.0401876359063187, -0.2607819000583592, -1.8695174526771257, 1.064198023843708, -0.6495132554052275, -0.36561786742375335, -0.9834125352679258, -0.09167735794719682, -0.9573571831758138, 2.0339854431380764, 2.2188989341833785, -0.5934113114306289, -0.5057459614769002], [0.720764243579822, 0.5032151974703056, -1.8599214150455292, 0.33951490331967354, -1.765235544041819, 1.4579248746328646, 0.9402388059497973, 0.2696615935203486, 0.39938850102835066, -0.7801041755739483, -0.3815174269313227, -0.6075161182549197, 1.6424855820904012, -0.7130874439285851, -0.29671948886327987, 1.7354938721078204, -0.09618108877069813, 1.2619428385286302, 0.3861192137024675, 0.8567233633454167, -0.9567319702341449, 0.0951841220640428, 0.08040473699708454, -1.9536683163854711], [-0.9491512005124241, -0.4320013317434852, 1.2302591555331712, -0.9182516378513738, 1.1754082779377248, 0.7861061304557844, -0.46613353481964986, 0.768160495463334, 1.4672439192818283, 0.7478102775852377, 0.3448196128757683, 0.36052437782985575, -1.7455090611782826, -2.2485599559734557, 0.4354127614128249, 0.7611127011842811, -1.645104104539878, 0.8582201808787283, -0.13291859619920968, -1.2851802247300603, 0.6972594775022556, -1.3809242989322146, -1.2166250218069143, 1.7194751771821235], [-1.6228203684091906, -0.42980375611546046, -0.18833370933248844, 1.60156239116065, -0.243868676900451, 0.9302457844680394, -0.5626342105669496, -1.9660402970600217, 0.6673769399754075, -1.2326657033062103, 1.185552054042788, 0.8985037768744535, 1.5005613863521723, -0.2296742864361839, -0.7802445650486879, -2.7068677433164705, 0.8347078332320067, 0.29691315645487576, -0.29825422270005514, -0.9724435172051057, 0.3510964386076808, -0.49662082340332103, -0.5259788399387484, 0.7520190308423382], [-1.008149822816558, -0.19581696516389083, -0.7849816682371906, -1.8036217361109346, -0.9014055390324034, 2.014396235042124, 1.2387801298867036, 0.48119805091388906, 1.3643719483673524, 0.36293751586038575, -1.17543160414598, -0.43295458769732525, -0.8601419219449518, -0.5619193847068298, -0.8059543211361966, 0.09459274415710324, -0.32389678093259333, -0.24612803445612988, 0.34200855532889624, 1.0084923235757468, 0.7331471137155954, 0.48032054389197626, -1.7378826417547089, -1.1803268538713798], [-2.640600393674599, -0.7577540080386441, -2.594821870174894, -0.738097161272799, -0.10646733722154851, 1.2590815695821895, 1.2956488213953175, 1.8675934598604653, 1.402602052246299, -1.469036461394275, 0.9197291486644155, 0.6331260256921787, 0.5325588777624662, 1.138513519920513, 1.9817091184717237, 1.112444983865346, -0.3248562118114927, -1.02764914856664, 0.6684367273974169, 0.3399304970145535, -1.210976406800272, 0.17688730771693847, -0.07487032732750012, -1.5609468519996121], [1.316418130862066, -0.09635180799119807, -0.4615466611047859, 1.0066804604092021, -0.2746664027787255, 0.9848827809603687, 1.306525544347731, 0.6587510848131668, 0.7893399147109195, -0.0027832596295586515, 1.7981713803789876, 0.7681199282873374, 0.12313846515772232, 0.785173073018683, -0.10094106914115793, 0.7224376347679812, 0.35631380962090936, -0.1294762729869675, -0.07855148536617952, 0.22773538999384482, -0.8261026780292904, -2.766480573127392, -0.8511809897969196, -2.175994630215435], [-1.798287928192894, -0.5454658985228931, 0.7074840767935542, -0.878983747947244, 0.8898258889349934, 1.5817720972004807, 0.8303958422337696, -0.07181040719694931, 0.18944715969589224, -0.24237844641548917, -0.8905199106711515, 0.1423269315222454, -3.0706061128253364, -0.7876787438144247, 0.6002300398495395, -0.7170013967376851, 0.7431276218477736, -0.15459928590212105, -1.056965863308323, -0.01926587478529201, 0.8498773545949406, -0.50994119679929, 2.4556387984801797, 1.884229523781103], [-0.008666294967969414, 0.7359348485827591, 0.22499064550998527, 0.6434067750209009, 2.08728319792965, 0.23263768125431428, 1.6304738979140512, -0.23650294104633907, 0.45279099521461075, 0.20165561996240747, 0.44827826585818953, 0.5181676968074843, -2.3863727493954814, 0.4385615959722745, 1.490124721603109, 0.32137809530155204, -1.893422655476291, -1.7985914522525055, -1.28471173979879, -1.029048865941388, 1.1281877933777567, -1.9646642322456744, -0.7490331484910038, -0.8554454436917749], [-0.5751729446272812, 0.7660505414449346, -0.7758774969094293, -0.5163999093944158, 0.3748950997296586, 1.213451516428075, -2.4083545895453504, -0.6402528820513748, -1.712653424329588, 1.1935801365376923, 0.6260410615396933, -0.7015982828804259, -0.6347240770103126, 0.1260297545613172, 1.3267202787357575, 1.3125832413591676, 0.3971021731429779, 0.3148644150683228, 0.5352853318381936, -1.007306839607173, -0.05817763564424413, -0.04385477917993525, 0.5741983813176326, -0.14768569970064746], [-1.1820255314116472, 0.7388732543064249, 1.1100517872237594, -0.05299750350603484, -0.1191342167110888, -0.8373242738745612, 0.05470404617595753, 0.7030310489276491, 0.9748811817682249, 0.6706738171735258, -0.40359678723950065, 1.357950478644722, 0.9180818125596942, -1.7901446702831776, -0.05845891163224373, -1.4273539216976052, 0.843928229269182, 1.3472372125109493, -0.7726596633770801, 0.5616049050663204, -0.7432206827101131, 1.5046375427023462, -0.42113114244049477, 1.7150849484853385], [0.347414882457108, -1.6078401909123026, -0.4197344767538753, -0.46965568867694013, 1.9014036312305884, 0.5914790843876689, 0.21260920248420076, -0.7331542136864145, -1.4968545572386178, -0.2774725464441711, -0.3108037566582939, 0.47073099489723574, -2.295722420064599, 1.0383232642275912, -0.30928045806424387, 0.0953474358678396, 2.0277730384867705, -1.1346411718715843, 0.9764851822374518, 1.3029949806700618, -0.11985643038092651, -0.5235624531516918, -0.6493489299581922, 1.985530586018625], [-0.432390431352075, 1.451251515464022, 2.3599745672087065, -0.892357379148985, -1.4899799108111518, 0.8598099232770589, 0.6964513841976187, 0.04147063460271583, 0.1796727567040064, 1.3382015939938856, -0.48301753912879986, -0.38367777595925023, -1.4413240508308733, -0.6854124369417416, -1.988471155761363, 1.6181128815925248, 0.6485842494508826, -0.44118698338079476, -0.6478703167913338, -1.2061697515482614, -0.36335327148714086, -0.30060573702993987, -1.5835710017177405, 0.05617008235998835], [0.8525183381081421, -0.7337406433419722, -0.09424493044528921, 0.4579991364088001, -0.45215644911265385, 0.295769330368192, -0.3264443289425618, -0.8663828500066216, -0.2596835734110255, 0.38521209873132534, 0.7624109398806331, -0.7679418014989334, 0.2769098528807351, 0.6425052048440871, -0.12301289408210739, -0.9536404652015676, -0.22881598787709687, -1.0246793610838074, -0.21207944308295718, 0.7043534998949608, -0.48809573856582955, -0.22926370598182072, 0.8341732877459096, -0.5221292427805226], [1.1264794833067782, 0.5953270896151415, -2.054472404038527, -0.1284492180210525, 1.2754470444776498, 2.2373074926843017, -0.829936718625235, 0.40624000755926204, 0.9196607210401279, 0.6281731619637588, 2.7608526077478057, -1.4616820266030945, 2.0711245833558953, 1.362778636667563, -1.0102618045108183, 0.2658124284635136, -0.8032277528808409, 0.11172841269766462, 2.0072518341403476, 1.5394098649325425, -0.7767674725283784, 0.31256431401649776, -0.1283037678364287, 0.5774948903735493], [-1.7175396369697733, 0.2703543280991106, 1.810410570118235, -0.49426843426946593, -1.9970858179148403, 1.0082039632473057, -1.3925729315567028, 0.21654346111692574, -0.0007238210313905688, 0.6295419344773348, 2.5094017772152486, -0.9786869058943535, 0.5661553193267633, 2.464744647310342, 1.4505416069455879, -1.4058845674322709, -0.7753888731112067, 0.6791773187010832, 0.5553629717859, -0.1517099555482637, -0.0338441542206854, 0.3184958926268875, -0.5528712679062389, -0.08668684724293833], [-0.07346128856452487, -0.11004046822993863, -0.5278812606952349, -0.037261794814559455, -1.1504742415212645, 2.518196935762989, -0.18612966215017035, -0.9235122475857855, -0.8986985142506754, 0.8020930433987743, 0.31591375340156325, -0.5574889285330759, -0.778766270911179, -0.524441492288063, 1.1523959869401679, 0.5216226711511478, 0.28855861929504767, -0.6422037220983706, -0.7159833764706812, -1.891418977468275, -0.27919764739799524, -1.0819201802808258, 1.0358737263977698, -1.0484521765983983], [-2.2911992844444815, -0.051488615599534604, 1.0520882062033385, -0.5008916834975727, -0.09593407637878076, 1.1875798251647223, -0.8216512510550968, -0.27524807338585455, 0.6803853036375844, 1.864914997389825, 2.1362095299968056, 1.5217284151712513, 0.5788951167316377, 0.6169049047407454, -0.38494154153513427, 1.041282941522895, 0.10695387749704116, -1.2868684955918295, 1.6754515353863373, 0.28881592178574345, -1.4126502687881786, 0.38173974734266686, -1.4725700096950851, -0.6232940014568119], [0.1221956211910998, 0.3804565274234478, -0.20304092517748076, 0.6654856420877392, 2.4081631558485777, 2.349062360923312, -1.5363549372281846, 0.2096804349639429, 1.6192016864442997, 1.0964147182517088, 0.10662626557480624, -0.9950594168926659, 0.4112300456915825, -0.45596193776107524, -0.8555221268341388, 0.4380241985786905, 1.4511020057927642, 0.24569574196258256, -0.4355298735364062, 0.43519278536245176, 0.37864123051352233, -0.16341836043629124, -0.9764721688795861, -0.308371071921322], [-1.376450942001237, -0.7425436874635619, -0.6312267335996599, 0.6759517863172056, -0.42769022240133214, -0.7197587872878511, 0.22330632156525476, 1.2817140949338657, 2.124441681080485, -0.1973709091412502, 0.15497525554860772, -0.9375301757331157, 0.35754987141216354, 1.6468489123198866, -0.032627539030217194, -1.326857679420448, 1.9775267229689484, 0.3222810939530498, 0.0438466340221973, -1.2806512895022526, 0.6526393355746974, 1.116054363242064, -0.3388783532601956, 0.3434137356650755], [-0.4747061581902052, 0.43456494689188535, -1.0242457088548527, -1.2253513488908125, 1.863412182402828, -0.42845064679703215, 0.11004553377618126, 0.8037572493098563, 0.2149182249398773, -0.2589580098284498, -0.7732762335219056, -3.032986210776107, -0.8942963461254104, 0.6847821098987877, -0.8955505170967519, -2.212810831085719, 0.006884768171972914, -1.5166203182862616, 0.7548978397940317, -1.799358546754316, 1.1388659109669237, 0.00024143163109239618, 1.130112214240787, -0.8146024899928965], [0.5604095332930206, -1.0533638023024952, 0.02177506637399369, 0.3569608070195547, 0.7666605398867705, 0.9331166782788319, 1.062392918275425, -0.87528460960807, 1.7618314854886314, 1.1879102660291188, 0.723345234635889, 0.5155630171763342, -0.6440630282904011, -0.2301429556997566, 1.0155021557813182, 1.8470776472141572, 0.5298747454605177, 1.751446047298833, -0.6804322388992169, 1.2629096244656421, -1.207628682948515, -0.5759401304299263, -1.0186980372552683, -0.5078001838157369], [0.4632998286577114, -1.1953299142397846, -2.620246740491392, -0.5627251702724008, 0.5601117594198808, -0.9061328728591641, -0.34505524140924476, 1.1415003247339672, 0.17727358985827146, 0.8481030669759149, -0.5490844025397921, -0.2721054833024954, -0.28699870075894485, -0.28835238982991884, 0.08055556589147382, 0.86587041005837, 0.7678582562240014, -2.422770366612328, 1.2651617120898384, 0.5732822038733982, -1.2614236282962303, -0.6649471751414776, 0.4630921909802979, -0.7954450165553003], [-1.865598982900507, -1.3509074716454765, -0.6137229246941083, -0.6162205749690519, 0.16572590155091416, 0.3447948506796552, 1.2679190552121562, 1.214993955124621, -0.5837453285166205, 0.9772127817282925, 0.6676822875496247, -0.29457025906359513, -0.5188811986650717, -0.03955013886608521, 1.0148068879599783, -0.19562763517341575, -0.8986132525343087, -0.7188362309258757, 0.2670941574332916, -0.46916811507033973, 1.1624140107661138, 0.5428366641610801, 0.7347132631793506, -1.1154507296590173], [-0.1470553304112537, 0.9702643563323626, -0.54656686441141, 0.3467771442802903, 0.6217417979117913, -0.24408437095037236, -0.616598621564407, 0.18299691020640563, 0.19070616816190802, -0.7077288065045199, -0.3820875333125512, 0.14605206709131602, -0.9719401450288054, -1.2146437656658033, -1.5201557103790142, -0.5109970284818997, -0.5848948917176687, 0.20006309194803346, -1.4446499346344954, -0.8049858380606945, -0.6504783847316645, 1.561487880971083, -0.23471226404370724, 0.141022017405277], [0.20839515357793362, 0.4186045691685348, -1.2803705411453519, -0.5759356131954663, -1.012335290578225, -0.16476097624146308, -2.321513297110564, 1.1928540486589958, -1.397130277503452, 0.3172389978167466, 1.6232189491920854, 0.46105876566728143, -1.071935677232361, 0.0788234810283504, -0.9570499349494326, -0.7283351830390139, 1.5542741916510547, -2.2497453916931827, 1.1944686263229403, -2.1704709785157386, -0.6341222722348056, 0.5154120052133351, -0.43858102726460735, -0.256394489732561], [0.14118895984674545, 2.560530918359374, 2.198323977413714, -0.35618032056185445, -1.1299453157769628, -0.14175111568919166, -1.088773174398113, -0.5259365066602992, -0.007051681718771533, 0.8661794709034486, 0.44305904842173416, 1.0193166461861036, 1.393892530671621, 0.179666191656442, 2.10127725507137, 0.17908628631303375, -0.7414371955828869, 0.1726454728928961, -1.0959052600386527, -0.7299691512662123, 0.03655523945656536, -2.2227011577025686, 1.7710996505371448, -0.8308348286856464], [-0.9066241138324325, -1.9077992591228556, 0.04023312845350061, -0.9610940194133983, 0.4387437463612571, -0.44288979636679177, -0.3527063297625675, -0.9495141651899855, -1.522403361401054, -0.5028940645063259, -0.34229731301297533, -0.8195201663917144, -0.2972112715806052, 1.2972183054722077, 1.7296420719314014, -0.13817821383887152, 0.524130424330256, -0.05182948915063883, 0.6901211768833179, 0.014389578319208163, -0.8725902006018772, -1.804236329618167, 0.704694009890113, 1.4805278711010506], [-0.48108917154351405, -0.28456652110312364, -0.9126403925669456, 0.14685574351648298, 0.5821950273220112, -1.1859611836826558, -0.7819403617976828, 0.7946623443867045, 2.001564260015903, -0.43590274931396544, 2.7042076091833462, 0.43444450803136275, -0.1373649662377067, -2.380281415351068, 0.5285777050261997, -0.34621172422669805, -0.3834418173113674, 0.9167631599309309, -0.26939949852141853, -1.161670308002326, 1.0177346824018882, 1.0334494335369198, -0.25247686653386553, -0.44292388377783737], [2.370704474719315, 0.7541429718727015, 0.546435388892702, -0.3825852184457768, 0.47169737402502687, 1.6800597961327843, -0.3861200522500437, 1.466398504892215, 0.4385515613786506, -1.5638170761899723, 0.16341034322463938, 0.5038554983701743, -0.12520701852697846, -0.5739334396492655, 0.7723493835105437, 0.16279868518701704, -1.1391528894128464, 0.1395352987543886, 0.7395709572488314, -2.406741414432526, -0.007366424557139985, -0.30535576951587434, -1.3289289888106017, -1.411835551236758], [-2.1500615468724007, -0.9144651571555685, 0.06933732600550353, -0.5569187882691241, 0.7708255948368399, -2.533052073614463, 1.1746560973581393, -0.04755396092107634, -0.8194989698986659, -0.31382064778358054, 0.09561878132877531, 0.34418947978499237, -0.907660806922947, 0.5922223511592687, -0.7538829171466636, 0.633025680666283, -0.6908135610120103, -0.08927174102322732, 0.3023949169214588, 0.6392133186957388, 0.3513177423052185, 0.05418454598932774, -1.5074731527307017, 1.4349113893638439], [-0.9732126294696938, -0.8723262615232572, 0.17066778623973952, -0.06319211682805098, 0.22282706158709573, 0.7152842220872283, 0.47849116475405973, -1.530070653111212, 0.6392378957221597, -1.2888372344687518, 1.7300585620321436, -1.2818678689600582, -1.365716423035901, 0.33706971123748675, -0.3816704852989691, 1.0976207918513616, -0.408985433692845, 1.2834825201647109, -1.0318433552053452, 0.6862970573592253, -0.24577387946623194, 0.22141819165708315, 0.8119642830974851, -0.33735860752474806], [2.05124567189307, 2.637824878998146, -0.9606023364752991, -1.1608007765941053, -0.323257946209517, -0.1347397852744869, -0.47351427879038455, -0.4672066160819702, 0.5630448912983795, 1.0975027385983156, 1.895197216963556, 1.0081777783881851, 0.7963318889207363, 0.3391014540340054, 0.8754998331849129, -0.9008190100407396, -0.4940240617318281, 1.006030025195075, 1.0591056818422284, 0.72302323552289, 0.817127822820489, 1.300604324952021, -0.40288226491418505, 0.3850610119889622], [-1.3271840622698496, -0.22841580186713867, -0.8779290493910373, -0.10516439265896396, -0.49150457278834225, -1.5714577616227303, -0.49984395181790975, -0.2532453544638724, -1.413101290996026, 1.6670491454362224, 1.6857013758670445, -0.4204582688962734, -0.06917572490269619, 0.20213548365551226, -0.4605821872379369, 0.17987313456030934, -2.0133504181228554, -0.7639017279491375, 1.4410096190582466, 0.801591940870051, 0.5266198198097618, 1.6072787759459173, -0.3125131074376964, 0.852013795673798], [1.0151686732988985, -0.18808737672990444, -0.5918014580466932, -1.2573088145652591, 0.9326007018783861, -0.03414892911342715, 0.7640628935748435, -1.2681843070992835, 1.841268263213604, -0.32691790423853073, 1.8725324350650991, -0.9899988354011557, -0.47515506674364083, -0.6812492835383233, -1.1291615133468538, 1.2944934482580868, 1.633189241946616, 1.1890646627856145, 0.1915118949753143, 0.36714550853284794, -0.0285405937476694, 1.4228116524200114, 0.8668125784252588, 0.49476874744935145], [-0.6135431650955341, -1.140991152149836, -0.2542495698817848, -1.4524998980351813, 0.1737379437654565, -0.3366996413242436, 0.24071670813831417, 1.1253549146716193, 0.32114120822073644, -0.35822592985664714, -1.6581661120935252, 1.2137558636684043, 0.724194114640461, 1.1976511743870997, -0.15154683094811622, -0.8403866698056214, 0.12988408138796917, 0.594077852725891, 0.2786712074332165, 0.41524129016015116, -0.8431539470315869, -0.7595053390273241, 0.22126577924974525, 0.36704266468622687], [1.527414045552844, 1.7342279938575156, -0.06650147039229494, 1.2266776912336144, -1.6110820915717619, -1.2659749040796586, 0.3343521276960067, 0.3565877694323542, -0.29892549733409546, -1.0551480018781467, 1.0755077565923123, -1.725715215752621, 0.8316587429264739, 0.2040206495314877, -2.0066462582220206, -0.6465610070324251, 1.8618136320033902, -1.2935026161646777, -0.9254574292232818, 0.4093064975828659, -0.6195835143650021, -0.004438960464108068, 0.07895699780774164, -0.9870182190711636], [0.23516163755865094, -1.0076473815931841, -0.8232728233385409, 0.920218812489558, -1.072704842594237, 0.9568499644720297, -0.9696122308030343, -1.3431974716265063, -0.14033967320973859, -0.957314562458927, -0.9814159219592112, 0.6045774914103055, -0.8949179957234765, -0.9287438085145402, -0.05897699290345528, 0.5247669407587164, -0.630231381747952, -0.31321833799927223, 0.19621191295206103, 0.15767483419707662, 0.4681242414217616, -0.08459077863230594, 0.04233221011339151, -1.0451961470489122], [0.9466695091480467, 0.5601344498807946, -0.31106658284071415, -1.294438640963945, -0.4407728142778271, 0.7072322330803403, -1.1256828351904906, 0.8219917798337254, -0.6983665228754563, 0.5162066602034838, -0.7505820349486857, -0.29082646221743313, -0.29267100089535625, -0.5390155993634684, 2.342264122600818, -1.1654454547150284, 1.2310759802648863, -1.9008860528450597, 1.2998087191501, -0.13794872300001387, 0.4825993792984454, 0.07613766708964596, 0.49828706435553144, -1.0992926817956163], [-1.8246623105282054, 1.7857901197364578, -0.8450667828308049, -0.14439430744324608, -0.8286075407157799, 1.0888720988833065, 0.20525767119552157, -0.48704464826112986, 0.8218245029720286, 0.5086548546527834, -1.8304214158866974, -0.4388016175824014, -1.4561537595153162, -0.36438730471608405, 0.07891270848665013, 0.28963899198319215, 0.1281031601227483, 0.4199650140268315, 2.2673163841216986, 1.2300136143821068, 0.33669248667445684, 1.5067002269516645, 0.6599326005580401, 1.0143668255008227], [-0.9491688907820578, -0.8834506893498648, 1.1871650408910734, -0.30583093079572576, -0.8620435899484935, 2.089234422868308, 0.11003750682817914, 0.2804478612914808, -1.10731757255286, -1.1836372192954356, 0.509937289120199, -1.2190703707823198, -0.8823105048060882, 1.5302766247549509, 1.7740326467367988, -0.38864209156798585, 0.16928844991101719, -0.6408152718158103, 0.808494639896569, -0.17828404112839025, -1.3188579406214935, -1.2353861127520107, 0.015261982078986606, 1.021592579472397], [0.16436892333370487, -2.157015206891049, 0.5210046315753405, -0.21661256339316198, -0.9056114194577456, 0.07942182984405528, -0.9930212563677178, 1.1012588869589481, 1.3567962065060966, 0.0688725825337765, 0.6736802714602768, -0.2601580120284434, 0.6517088953412504, -0.39517490487195284, 1.5595993208205405, 0.951726916969672, -0.5608005919261483, -1.1673624929363753, -0.25566803763573, -0.3011813147860847, -0.6816800670574658, 1.0372703067747115, 1.6477665960895862, -1.0892822008872869], [0.7720226783886527, -1.4906958571161635, -0.8513026534491083, 0.6194762004227933, 0.07560293239636257, -0.6755157517553161, 0.6468302468165524, 0.3252543880914326, -1.3718844639149812, 0.2690496535452167, 0.8492595942765295, 0.14029985060252123, 0.8731131055452492, -1.0978135593484597, 0.20837589134850565, 0.909948286163616, 0.9685948608988402, 0.13953101049310104, 0.7218151437090476, -2.1001655480525456, -0.8212755942140193, 0.22294939573545067, -0.5969691951774788, -0.9255787633486512], [0.9524888783419058, 0.3197207214290042, -0.31494033487481127, -1.807169075861335, 0.9163337331506429, 0.9987269962143592, -0.2755882803516434, 0.4564143312485883, -0.6445284019245561, -0.44219763637914133, 1.0204835957944676, 0.24052190014345282, 0.10707281620063458, -1.2006901060060047, -0.5075205733425172, -2.599946699204137, 0.9566428179755755, -0.2280322764798563, 0.47505349596425345, -0.41644179038174794, 0.6010748717763249, 0.0175740413031709, 0.2367748580242918, 1.511857163658388], [-0.509939647553933, 0.23394505935217563, 1.0499099725899135, 1.4727084059627615, -0.7214174669449023, -0.21918938286405132, 0.8582654229459871, -1.0228673712540073, 0.8777587607732751, -0.4642802452410618, 0.7827556106796442, 0.17400369420362152, 0.9093786081212951, -0.5191396392570122, -0.19424410197639475, -1.4952441936965752, 0.27041245379565876, -1.4406292411407324, -0.417951840566677, 0.24856330924894254, -0.7475325081981621, -0.6649798577808833, -0.28740992294870815, 0.00671948939926177], [-0.6857811612819115, 1.6126295832750484, 0.4185708171152293, 0.7688591081207149, 0.8121201802041818, -1.1260497807693954, -1.1132110773599784, -0.6404773089303085, 1.3933097112615538, 0.057344684116565674, 0.9071584440196483, -1.1990189960435593, -0.0013582328541237219, 0.4523387759950584, -0.835289516617373, -0.3176039926611018, -0.24872581596595517, 0.1661763831560842, 0.6762221160364922, 0.39638071822192184, -0.24589705843309595, 1.7860214581699687, 0.8378631247620315, -0.30138441550099926], [1.8732633298697352, -0.6507542756304848, 0.2144678585618591, -1.0823512977822733, -2.8210292909046046, 0.5460400758595803, -1.0200094609613366, -0.9643785779706298, -0.8801809138273773, -0.46085186016195173, 0.39058999382787685, 0.5944349783260773, -1.5453817513552677, -1.0778421375492433, 1.6801839431584333, 0.44701580455783896, 0.7400814502204807, 0.16488449291253698, 0.8545589350917845, -1.8510617993404899, 0.21694401673751534, -0.09878518700893889, -0.7675396465268047, -1.1361985953795557], [-0.5486898625567939, 1.0233525889140347, 0.8076185482608895, 1.1090155562747521, 0.7251919524225691, -0.36555424638889616, 0.185283124687033, -1.0046776057603246, 0.9553688628169038, 1.1870549277286015, -0.37990064064694595, -2.3172838199627783, -2.175123186350067, 0.19338648926822924, -0.44114425516643, 0.43494440532209494, -2.6185695056207865, 0.22808890109143357, -2.2532424554983317, 0.7525125466073098, 0.00048046991059125206, -0.01305055654577075, -1.203316138842618, 0.3001798526926327], [-1.0027567896606877, 0.4613547515000855, -0.365079551213556, -0.5519323335736915, 0.11278463014267509, 0.07835808280705892, -1.7355594598359811, -2.3422653168619294, -0.18223921198292714, 1.4816505603969436, -0.040307325098623885, -0.11353860369991761, -0.04899548045856369, -1.4943635445848142, -0.07861576991942171, 0.5291596006898869, -0.7175645453316829, -1.8939632409949863, 0.5544560932951654, -0.7707033355360362, -0.9563904194087768, 0.5745451141839572, -0.06124876184982697, 0.32535355332106064], [0.975579177398392, -0.7353064708184576, 1.4749487946122222, 0.6458483848063861, 1.189204158569946, 0.8187456418160389, -1.2906966472745884, -0.09481604660500531, -0.16586992732601527, 1.0759055435421385, -1.9154040883218855, -0.2171889140017487, 1.25097617377231, 0.35271602996507323, 0.7892421456556952, 0.24844005045314185, -0.520958015626282, 0.45855549946070995, 0.03485912575940588, -0.6869334218827514, -0.07519434576694028, -1.6344152684459443, 1.3967377828623824, 1.5312019907796197], [-0.7928103220915016, 1.3018718135630631, 1.027618159734108, 2.441020090009393, 2.377185526150529, -1.439946268571155, 0.4070613204442278, -0.2565635044389396, -1.782209510153371, 1.1413535736869975, 0.7765099893125477, -0.44303731166878363, -0.2897343187405708, -0.2525050927083953, 1.3741470971717455, -0.5377824841850548, 0.5192830786196246, -0.03381868403405603, -1.3339139075032846, -1.4352436687142505, 0.4740019500813327, -1.2523488401328848, -0.9371744468049232, -1.0757459957365076], [1.2901841936483125, 0.276196200463197, -0.5869504854090557, -0.8123543920804522, 2.4077944800043074, -1.3839103476874801, 0.4894302460582375, 0.24573742241085947, 1.1796921511766838, -1.3809124933667576, 0.8347729992155922, -1.331973512545261, -1.892622502297387, 1.002124535722831, -1.0454363839614231, 0.7314920676148935, -0.2493005674543892, -1.3482427099947232, -1.8565040338785517, 0.8643130370702405, -1.3120955053505146, -0.3692103097489165, 1.6762874832433872, 0.21244299080564782], [-0.34008757977027676, -0.33890941349918946, 2.193083583913979, 0.10486830510996446, -0.30440149199250705, -0.6073800383802846, -0.35929631484938984, -0.04560356702139082, -0.5374130388245363, -1.1720048812437283, 0.8243887243949471, 0.8382937768367829, -0.3070714808043918, 0.7552016848665614, -0.31568371332026285, 0.1861837508535245, -1.3722195400112405, 1.0996563509151807, 1.2474177022704565, 1.4050909799220754, 0.5678259142361639, 1.6534655863429553, -0.5208431878201739, 0.3878099488698123], [1.4251702236233443, 2.579776104909453, 0.05652316963650693, -0.09924856313788664, 1.3819905030033408, -0.3144736525948988, 0.07477995445369452, -0.6782005432334677, -0.1590147306291679, 0.10195399376016225, -0.9778160926190503, -0.6790344538987736, 0.8561462262937555, 0.04116606176434216, -1.6695059093198823, 0.2281242460053236, -0.5536878137766164, 0.1746300841589493, -0.10370444456096144, -0.4578204464151797, -0.31200506822820995, -0.6847684595178724, -1.134993465688252, -0.08244343129062749], [0.6542829811204998, 1.35500304871, 0.47486092418168874, -0.15549319280696444, -1.207694113884013, 0.661604447406826, 1.6830065113896904, -0.8019179018965301, 0.5733878591391811, 1.5754395685013696, -1.25148519997077, 0.7137150066319803, 0.9853776909239302, 0.7097061942583236, 1.0412275821339727, 0.8021475163063074, -0.6213279127622514, -0.5316333665151229, 1.0310992781212904, 0.013117331611271895, 0.5454715177864854, -0.7652651434098926, -0.8338951854084449, -0.8347090537722579], [-1.2489263568173523, -0.2472127797919613, 1.5020147327208808, -0.07075115927310005, -0.6227029429943436, 0.4769817162866288, 0.37773831658254325, 0.9861238668356772, 0.6917249699828109, -0.04984974296340212, 0.08677733498232892, 0.5254000826634245, -0.8490114698651594, 0.241150005664281, -0.6136000249101929, 0.2135780391155154, 0.7499521495047067, -0.1682404041757417, -0.7646444795219716, -1.3468275031049972, -0.058693980568387746, 1.3841486966961585, -0.2436348626938427, 1.0813879377674531], [0.7078716583865541, -0.5891153993861958, 0.30112690200999304, -1.6493367845292968, -1.2479319262482471, 0.5291376107211753, 0.9628431890587318, 1.4923715622509695, 1.5578483459576657, -0.9628918590308514, 0.38969348824453215, 0.011986231638130984, -1.832073121698321, -0.1532953115828083, 1.0865865655816642, -0.18403830994300757, -0.92750445878697, -1.4040503680908545, 1.350879713440689, -1.161753341828269, 1.010237096300547, -2.0213853913052597, 0.9842605859527244, -0.23130386890792393], [1.251470891433996, 0.6642498588824053, 1.8262441968757561, -1.6915744266655728, 0.0582479870313535, -0.46898098623878826, 0.5235166760631536, 0.16799066850208647, 0.2073100163945727, 0.7359670385905497, -0.17487134911033528, 0.7443561885011452, -0.6561156361121057, 0.007385849251179669, -0.8609845431075519, -0.31565151781476347, -0.4626575140073675, -0.19473169898539638, -0.6763716476020005, -0.9734610105479176, -0.6693287431018069, -0.9684634080693465, 0.41020510219946377, -0.21392773296585207], [-1.7441287847585507, 2.189147264276353, 0.47855353041879906, 0.6140581045835835, -1.6653796790209485, -0.5738122772064038, -1.2420939004664495, 0.2931955015427603, 0.028731945005780045, 0.4306460247058012, 2.3240611780131193, 1.6349519623091102, -0.3442907424506283, -0.5913221547767147, 1.9773063530243806, -1.0850732992001713, 1.7188356808668896, 0.9341970202755834, 0.940342506201155, -0.27770778324668854, 0.24769503786463792, 0.18666068324708426, 0.30965999500261016, -1.7661687196001], [-0.402379040479563, -0.15058866444823024, 0.08342785774902181, -1.2693383449450042, -0.9211931810157217, -0.6454020471159869, -0.023580245702446788, -0.10575008917260942, -0.5118776799449805, -1.65475524876804, -0.28868290652563733, 0.3657423515930001, 0.18979205257148327, 0.04669732884750302, 0.7843466045140518, -0.5226811381704005, -1.2904582557617978, 0.2840710714554625, 3.813339723632378, 0.5635749615565385, -0.4091894452111864, -1.1999947574600824, -1.390586568764512, -0.4628888996290081], [0.3005936942603981, -0.5210586288236801, 0.5847439964757983, 0.7131966749073232, 0.1331676029699237, -0.6834538630069297, -1.9672244732815982, -2.1884740142824666, 1.9098042377648683, -0.2602366116898206, -0.607107902717011, -0.2595922750820299, 0.29298135422460514, 0.11295096974761293, -0.9117528308867787, -0.36265853418466437, -0.15052977133906512, 0.5664226523410044, 0.7477994770814858, -1.1233447745219767, -0.7082734468746368, -0.4340118630821361, 0.7542380488110356, 0.610091921423371], [0.7106139873778696, 0.3011401727970067, -0.3029890398922389, -0.34595632256803527, 2.2904940156480853, 0.04880522530149461, -1.7538886021984328, 0.2307812680625631, -1.2750068316176677, 1.6666318456403404, 0.14400273729981003, -0.5642331641710963, 0.8119890115856048, 1.800280311898878, -0.3819948053184208, -1.9298688355468017, 0.5625753959911636, -0.39788756530992986, -1.9028187963079626, 0.19387596921791483, -0.4817526523553377, -1.3171547745709355, 1.4667191695626778, 0.9659354245622946], [-0.19235670425372534, 1.0334089833598699, 0.6714551259318753, -0.6034993600815046, -1.3863291726011053, -1.0115411625765018, -0.47123550363124134, 0.09204269236791111, -0.9203321371288501, 1.0463520148457621, -2.1427248542477235, 0.8838495691805257, 0.09724456293035959, 0.45826913326408303, 0.2950430389591547, 1.1268438453016711, -0.31400166251567, -1.3220383754061156, 0.30959945964392344, -0.8430814253538071, -0.8556983185744109, 1.4391938020349053, -0.8754738837884353, -0.0005420830259114009], [-1.6580436017450708, 0.255923938106387, 0.6164149576594916, -0.5336035926101743, 0.6727893137895888, 0.7574322898292122, 0.2956405157828043, -0.8748339084399229, 0.3776142260851258, 0.6551518012080587, -0.11626649698307549, 0.7216322353284379, -0.13200960827036362, -0.19444280867852765, 0.27393722088624717, 0.5028347404272552, -0.3501805390697982, 0.8533687225460298, -0.3628147648235599, -0.27462555836848995, -0.8344221386971119, 1.1531426198778165, 0.546014077648257, -0.1753092971767187], [-1.3545361693115445, -0.22602969786130217, -0.28084255791648005, -0.683701057665354, 0.30346167621237513, 0.49868562059371063, 0.7730706315453795, -1.0727697267281433, -1.1208065452653555, 1.3104133851753363, -1.0064496843322865, -0.26704430294525994, -0.7999903671501678, 0.42732186699512664, 0.777731730605135, 0.663517373359532, 0.6842316308990058, 0.2991171812645839, -0.011175419961125903, -1.0755307220249106, -0.13416923787753463, -0.9512248148014582, 0.7167450104437516, 1.2491019818349007], [-1.4701956263637157, 0.4932614262510498, -0.3508840835514488, -0.7287339727522704, 0.0241720533587526, 0.05677745849920249, 1.1867394020611337, -0.677388756020571, 1.6525825432807135, -1.41423986916667, -0.6129629967532357, -1.1804861156971664, -1.0655401307040204, -0.03793615277352787, -0.11754186667827114, 1.080952824438332, 0.08167912314141475, -1.7139949892688942, 0.18334226379135385, 1.9444176315718003, -0.8464118204166291, 0.7318277503655084, 0.9443547324694178, -0.46485941302434525], [0.8334935531141555, -0.4904365326196484, -1.315191773836612, 1.3329608357051703, 0.3440860510115364, -0.7745077086482177, -0.8306321472333491, 0.9133243673067953, 1.6026201839044019, 1.3253911322570153, -1.6736167427105881, 0.016866245062871158, -0.02306764682103445, -0.4014120253684341, -2.2924401291795524, -0.7546551526686547, 0.8162093949795955, 1.0813588871906195, 0.05591587573533743, 0.7331198934193659, 1.2106759204214668, -0.5680141964287857, 0.9148768909039929, 0.3049277548765687], [-0.6984966743500558, -2.0260343341985494, 0.6313450602091676, -1.3441500279681335, -0.21113413735132763, -0.8386087996722611, -0.5379201826227015, -0.08344333896236043, 1.7675391196930337, -2.435206310381724, -1.0934002606087363, -1.1504145493245463, 0.08365041404092972, 0.5012504371902612, -0.16685210459260358, -0.2558557867136086, -0.5354212493324205, -0.22109479069063384, 0.6564929531764367, -1.5102487693075743, 0.16692182087847804, -0.38380241807514975, -0.9368036376777399, -0.07174017621600261], [-0.5473702586825445, -0.3234686292325331, -0.545731404333492, 1.2467503576035168, -0.8631985453733145, 0.3078954547021563, 0.2327818467607853, -1.2172730901873905, -0.5184513353983373, -1.1192874332882259, -0.5774638824149403, 0.6536709304042329, -1.352133626863379, -1.5046564837125294, 1.860934424743373, -0.5625452990009289, -0.5456012947357963, 1.1399232547021423, -0.6788740160349213, -0.08676097621903066, -0.939335320006073, -0.6315658478723816, -0.9202477872296917, -0.9768679855251771], [-0.624854129966152, 0.1801755874604529, 0.2528357491800195, 0.959123774058937, -0.5712366141380174, -1.4352280865584475, 0.432507945713628, -0.24015473269733895, -0.06029224007302777, -0.8887286590070345, -0.12329782169686113, -0.6829000600665125, 0.4433404079822267, -0.16702049042278966, -0.3723449045273757, 0.3570076828974544, 1.0965704307134936, 0.5997876729968081, 0.4994784668699058, 0.00939488613703165, 1.292454646203704, -0.1407191388419745, 0.47784664026511775, -0.9591808103965005], [1.5855909729582938, 0.570433608494405, -0.5221852522222273, -1.5993844207093941, -1.5745544393635578, -0.2849722974745026, -0.09206961631576235, -0.023951003336942684, -0.240760964174178, -0.328508929847558, -0.377412258346675, 0.17057746439110777, -0.9923461885286825, 1.1345250793278179, -0.5408017600613835, -0.5282355402504367, 2.1448813132991744, -1.0030571860804298, 0.540811138781017, -1.470300800514226, -0.8120132779582091, 0.1744844800721201, 0.791380824075154, -0.8559837973049047], [-0.8923126300074369, 0.5681096588936051, -1.2016239725850912, -0.12054017488416671, 1.710562702641439, -1.2810205665074734, 0.8532021949389068, -0.17446102293591728, 1.1468363006749513, -0.08196841183731914, -0.4291137398029399, -0.48221631200212256, 0.3349019628877511, -2.3292925078811297, -0.7006800110045731, 0.04316714324450165, 0.2603753467077487, -1.1018111593092188, -0.0037183696486497546, 0.12437058781488416, 0.5679874701002374, 0.6652858380454257, -0.523579218736539, 2.309645945510382], [-0.024014993992461164, -0.06536216248811103, -0.5188888958286367, -0.1992584043776292, 2.6323291425201445, 0.221009125227224, -1.5658721167411538, -0.11467622079315945, -0.8493558671002565, -1.4749065040929508, 0.009636638555365397, 0.6592118660304684, 0.5196938283116606, -0.3442695589818728, 0.8640985453932836, -0.531303295474431, -0.539420793131412, 1.3118522952348453, 0.9230384589433043, -0.4207406925229832, 0.48306216833063514, -1.101200167972445, -0.050451610468317414, 0.3529549803946668], [-1.41415804965176, -0.13361249923206558, -0.12676856622722457, 1.4877365975553576, -1.3345442169441877, 1.2719877309548067, 2.0133849963195725, 1.3242198280531006, 0.781730246716019, -1.3075287658678816, -1.2899811618252917, 0.13763517023140326, -1.7711066853235058, -0.25185462843951684, 1.8160615836443463, 0.6389736069707005, -0.789909388432388, 0.5937164287128047, -0.5158847571511089, 0.3003529483849641, 0.3245510338250055, -0.5391629677140466, 1.1337938619753172, -0.32215195124327534], [-0.14594966328464765, 0.709698527619689, 0.265087749858043, -1.4578056073287238, 1.4651135853551498, -0.2401650036903675, 0.3521360053299606, -2.5082289205465425, -0.5256740705781328, 1.914183934211555, -0.05493858419029232, 1.031199861744772, -0.7798330182456955, 0.5685643976103696, 0.7112755969922709, 0.4372874425383779, -0.6723690448892627, 1.2729705220108718, 2.036011658303984, -0.4837650424139421, -0.31132053738458276, -0.6905889754686013, 0.23435345066012145, 0.539796034620285], [-0.0031897389062549085, -1.152911680631897, -0.24608817569719982, -1.8827110696477967, 0.00024026488282081254, 1.23552572217006, -1.7111680985581714, -0.021300565938266756, 1.2909367993796514, 1.1707282225617954, 0.8914816649717373, -1.6489631985668285, -1.0118525904885276, 0.8041143618605324, 0.12184786325004364, 0.241375606196294, 0.3958615561124321, 0.3823951794288808, -0.6238302207831179, -0.0848436780180374, 0.6661143080752586, 0.026041805916040474, -1.5995665384634181, -2.2321203106781295], [1.8587907852075927, 0.37959685052428577, 0.08500353469420392, -0.3725184916078122, -0.2734937519245119, -0.9005179546178992, 0.36675070102614166, -1.1566963414644817, -1.7259170729216788, -0.2753916398528904, -0.6233348092617143, -1.2246924394300194, 0.2785506620751286, 0.5396312322733402, 1.0832399509356199, 1.389800632221952, -0.8369074703700643, -1.8333325027876015, 0.41342762606435624, -0.633877101145633, 0.6880655250014783, -0.3659578337212288, -0.27324892156106323, -0.6881506082064122], [1.564086724884635, 1.3376744249315413, -1.2076546063821387, 1.358116023571167, -0.22952962915377764, 0.183755161923814, -1.0826574986556399, 1.7348285783102193, -0.21865784947055258, 1.35713373861944, -1.393494674621088, 0.6856783565059422, -0.20596566274537925, -1.0403984052235722, 0.4308166077451906, 0.8488230426686213, 2.774776463315994, 0.6772144421798458, 0.6482345644101482, 0.261841500923349, -0.6609511279122894, -0.05901220359274642, -0.2036499945557848, -1.4542442343906357], [-1.3187860104122684, -1.7122568215320315, -0.7745635630080367, 0.5478570920139973, 0.21383891562929225, -0.5704496774878308, 0.43695731968683227, -1.8343877030381457, -0.061981839100820176, -0.22141559658249904, -0.4438235530067484, -0.9204878254419051, 1.1042283873889172, 0.7448874168895793, 2.192702009302713, -1.797655720174748, -0.16678111245549546, -0.4802079831209941, 0.3996809771437421, 0.7880865112269085, -0.06266847598572725, 0.35529515858345095, -1.6332629103196585, 0.08834739205753671], [-0.32159895641236186, 0.10948039632160565, -0.9395694039459643, -1.0848524700752238, -0.3429896788682596, 1.1268972966323387, -0.4776352958151153, -0.1122166727810491, 0.9880569391577102, 1.0015268453999284, -0.770424788878641, 0.6452240027655692, -0.1070270391069124, -0.03517292833318201, -0.5524350849697393, -0.7825136677873404, -0.34382578552192916, 1.1211440796159038, 1.1582750310611167, -0.9932659402457062, 2.1711268935137116, -1.440160114228893, -0.8034275201425517, -1.9887948054491331], [0.7780994180569957, -0.8744327986419089, 0.7675693437757256, -0.6668253337036109, 0.4321249291440349, -0.3988316174878165, -1.680488299070633, -0.5058593401983716, 0.9684302756883781, 0.48228097671293596, 1.466268508296898, -0.3335726734060161, 0.14680530255942542, -0.37778832893490855, 1.034949644010613, 0.8079552544707405, -0.9509501588230027, -0.0905044690192824, -0.3424226339072993, 0.38628531490706164, 0.02991315626991297, -0.6108856426109142, -1.0051084292594397, 0.26025861336075484], [1.1704241281536358, -2.078322872101532, -0.9230257249005465, 0.820427016380564, -0.1062012105652183, 0.4790353680801432, -0.7098704398727804, -1.4317544353218785, -0.947781151846182, -0.1006906693496572, -1.4649231082319698, -0.29255763994853234, 0.18131381637397673, -0.68015741964888, -0.38700714137292275, 1.57102500562682, -1.1936142602672302, 0.7413175771620499, -0.3248592855486889, -1.3440059633029278, 1.578958272160226, 0.4646632403426739, 1.074490056306929, -0.4558674299057516], [1.6858343978855188, -0.24258408299175369, 1.9927918902272939, -1.823279867958145, -1.0404352302402462, -0.28500938700927625, -0.7123052575180623, 0.3285950773442914, -1.549818482981704, 0.31461925993984186, -0.2823000766971176, -0.4574168889104895, 0.890301866625046, 1.141296906239842, 0.09335455390193252, -1.372064180851047, 0.3023063822361364, 0.05594648249945706, 0.28465663556778137, -0.04184290666615205, -1.5702381795300007, 1.038125434672407, -0.045072002257959175, -1.0736067025745013], [-0.7096791190442922, 1.1165795286211724, -1.1650203271654243, 0.8195125022197336, 1.4703751766051383, 0.2577444771731357, -0.9072021344668062, 0.7891016030417181, 1.3378910337111314, -0.024070061043163445, -0.3195794592062083, 0.2597324738663622, 0.38935083534682485, 0.26640803239559935, -0.2571262876743176, 0.322823361167967, -1.5324935974330274, 0.23990951493771273, 0.2988072135644692, 0.649745550284252, -0.07462190854091837, -2.008918002953856, -0.02611352394263362, -0.4386359623710368], [-1.577271837926538, -1.4300655787698207, 1.3047309906749587, 1.11491954847948, -0.7751699227406927, -0.5550227773365962, 0.5000933382805506, -0.7893486635599579, 0.5411006430090143, 1.0116780264230865, -0.5710106145194195, -0.022423991541585628, 0.3786194546619863, 0.22698027786400482, 0.3363958957684776, 0.5822561631772308, -0.574426994002441, -1.4692941859250983, 2.120129595814174, -1.0579585462241323, -0.4987380996947537, 0.22040329224290875, 0.12336016960532858, 1.2285526469065768], [0.7355840986837237, 0.5126168457448337, 0.5401185731190179, 1.1568300381282874, -0.13250897818142301, -0.3406439612158769, -1.908685390505308, -1.3122177654761962, -0.32788148239358317, 0.04714657948082561, -1.1870826411242332, 0.28425032132860256, -0.7502392735872634, -0.1937591930750357, -0.26130508262496577, -0.7133487957928664, 0.4965792341372056, -0.21195744353504953, 1.2858784844668156, 1.5000189907209707, 0.5101618116827643, -0.758031133317975, 1.30719500191883, 1.117095117996873], [-0.9712467725436725, -0.3542531863030096, 0.9803282424574336, 0.9407526970837398, 0.8998965653707861, 1.0856501588669694, -0.30953140133445667, -0.346955390869474, 1.8372917120938963, -1.1234706825421106, -0.9422066736731427, -0.28238799535723696, 0.30315298361430043, -0.03398178129073411, -0.38780114193591525, 1.3143554413866985, 0.8407914756150001, -1.772442422541736, -0.6586834804065048, -0.12296082092131058, 0.0919765581345378, 0.2437242449220853, -0.04957611289166848, 0.6482644846220317], [0.8220384867939572, 1.3476724219891614, -0.782141439812884, 0.31147412015729964, 0.19506897248062358, -0.2985950367892407, 0.3710807072667492, 1.673644211484729, -1.7200384823299353, 0.301505188457785, 0.8539084863119563, -0.8459142867195506, 0.16970270685713834, -1.1373313041772375, 0.529166880791668, 0.06559215816293468, -1.2603916989362092, 1.0992894029194777, -0.05341383481389194, 0.294549234387683, 0.6827154803858805, 0.3628833098621685, -0.4137738931073232, 1.0222835629418316], [-0.10239306606475383, 2.4219988561575665, 0.24226783668967522, -0.5336474993495067, -0.3667422182129011, -1.5956753468481444, -1.9803491959992396, 0.05445730463896802, -0.166487978249932, 0.8299305757729867, -0.23464017102686308, -0.4101849759925106, -1.823487414183623, -1.9535325383972275, -1.6890014567320244, 0.027792549242018957, 2.946490588285451, 1.2938329097150219, -0.758958488899772, 0.5421728845905573, -0.8558871879235623, 0.5711823844053129, -0.757547606461272, 1.119744183959242], [-0.9847633773267731, -0.07853048162921616, 0.46786989091420494, 0.03814708553213931, -0.10693966169755455, 0.31493604700327515, 1.1849102811073038, 0.0904002963625063, 1.5172625868034266, -0.2957105537062881, -0.7273407821546629, -0.4048318458847892, 0.43005666532659215, -1.366009479048068, -0.8699285566482174, -0.19836875395051276, 0.4576173569097967, -2.2154598961737615, 0.7760245140256894, -1.3286844385993644, 2.0358521380479715, -0.3517382659069065, 1.6838059657746571, 0.1817389265189966], [0.17078178386004522, 0.9703157591645956, 0.3968022205451308, -0.8880629925741214, -0.13375752419933482, -0.2593783469813784, -1.3369707220619624, -1.668086319479027, 0.35015698833524744, -0.33047575509816096, 1.2395642023392028, -0.21549015531908625, -1.154652706617892, 0.14302929699975517, 0.9280822672540084, -0.2985083019649766, 0.35380754569443956, 1.0054484752353625, -0.8128334551918138, -0.7721131719237212, -0.4085692809786976, -0.29660892130157096, 1.3652572933387424, -0.1314562489641379], [0.974716785586797, 0.06632222456204231, -0.49574841124492963, 0.18924695189165536, -0.6762040953727014, 1.4256992556593235, 0.08652914320062277, -0.7461498687435343, 0.8780952901511856, -0.1843968081148264, 0.3114332604564024, -0.17631375794367815, 0.2868930081205864, 0.4852298496232476, -2.496814910582933, -1.7960434356891575, -0.5407274100343419, -0.4997925413870907, -0.6717975614011256, 1.2370625414747547, -0.3315195580740016, 0.33847463250713306, -0.2152872311757051, 0.1410940583668951], [-0.365228451286887, 0.48266205237633586, -1.0836840900062419, 1.1368739697196832, -0.945616610249832, 0.5331646950077211, 0.4485911381192103, 1.6015679498145992, -0.25588712274002084, -0.0016746763954831416, -1.5150214307890573, 1.2053629549745943, 0.17459846634913964, 0.39702450093380476, -0.48026537474822667, 0.6400232949482195, 0.43053467457337097, -0.3884910610204104, 0.6811632143555, 2.0816528779110044, -2.2638229653268267, -0.21507307930783381, 1.2435749439643968, -0.7227355233839903], [0.08128754367740776, 1.1421331267824517, 1.1927712888085986, 0.940814597867118, -0.8328790726164286, -0.5508506564858618, 1.0549783333767404, -0.13041544209322184, -0.509889042957107, -0.5625430009540626, -0.6814064630213849, -1.936873120991969, -0.2703768452964135, 0.4074578774060706, 1.6752878769007455, -0.6327327758446485, -1.0991687285276446, -0.7004237433804739, -0.7001064838732164, -0.7527422560546851, -3.0692691108570087, 0.3707716682435236, 1.415755015090582, -0.3792432433296506], [0.37814396063329747, 3.3674410099621412, -0.16463507085899015, -1.3731844084846263, 1.1598957113054118, -0.491618073616188, 0.4641056051354965, 1.4649813254287518, 1.2402791930759678, -1.2286291306693362, -1.2786156004425677, 0.47321954571016983, 1.160911349824863, -0.8030424994045392, -1.6936531467405826, 0.8549383418784962, -0.04888224000656563, -0.392610301597004, 1.5621135565656241, 0.34933717813132176, 0.04674264490422421, 0.6358642479627024, 0.5066213599510987, 1.0759920546387867], [0.25651411901362, 0.062471682072160035, -0.29962840512548794, 0.9188535153887439, 1.2940289322159269, -0.14516051713925635, -0.8719487738605285, 1.4786178347262378, -1.18527505586902, -2.2163111578831334, -1.7718439719026764, -1.0287415212029232, 0.35980594926654047, 1.3136774010359769, -0.3032694833144609, -0.3315603664067805, 0.31682709469425724, 0.9148247124438706, 0.4451008749991036, -1.6133662553059362, -1.0082853759450094, 1.6844383767372728, -0.9892024728456327, -0.851147667669598], [1.6205561817851624, -0.3487264650570209, 0.7711947499370043, 1.1303118954968638, 0.5916735197766638, 0.44523304427109656, -1.836047359971009, -0.9550275395995512, -0.5981718200397538, 1.149501126655085, 0.904518878623244, -1.6097320204478245, 0.7673866056155011, 0.9607884736748462, 0.697642498956772, -1.4161235056754606, 0.6754788899018703, 1.5415677123842582, -0.031288763982373596, 1.8704511605504004, 0.6154668734870741, 0.4119175059603511, 2.038326071120257, 0.2941632641216434], [-0.4584834444300967, 0.217715968406617, 0.06319718824426969, 0.2875570544237808, -0.6962868406072957, 0.32284362209780604, -0.12110320419926998, 2.3197442171256095, 1.1768918803430277, 1.0900572374584727, -0.4107710932983173, 0.2076652231326186, 0.4623519440681731, -1.55709897039204, 0.4738317141062154, 0.27408888384351854, -0.7133245956133482, -0.22685659030142663, -0.2853393439941078, -1.1961755576779471, -0.21791330344407742, 0.40122371600981377, -0.3150413476276647, 0.7959550171116053], [-1.4339344328090393, 0.69575232088788, -1.362665481031948, -0.45781286156605056, 0.988912063350256, 0.24808377320159503, 0.9126041100469594, 0.043871167565238706, 0.43907567767815814, -0.42699273590257897, 1.2789755860080818, 0.38429074621163833, 1.024136889981197, -0.31997626020635406, -1.4100129981517797, -0.9002990806091621, -0.6454256517140992, -0.5153566930588963, 0.9214718304373424, -1.9538071187067698, 0.11121729459225888, 0.14497204501268418, 1.7672407260551348, 2.094705286994839], [-0.30610788509439124, -0.02999009413760254, -0.4603057750640372, -0.22493480307323963, -0.7790894706150885, 0.5335771742679289, -0.731691778661146, 1.4947083203617315, -1.2412711555560898, 0.1401176425092697, 0.15365067767591759, -1.863654440307979, -0.04360260809037665, 0.2967421150897131, -0.16090791931796314, -0.1503689036512222, -0.24502734442393573, -1.6968576078396895, -0.8479447684891646, 0.04649444645782528, 0.5858918092819864, 0.8261526151425554, -1.4364994639281996, 1.0604361250611531], [-0.8166241325720014, -0.46467550644833633, 0.0869305437651884, -1.0774773750645081, 0.4429775110537656, 1.1553604058715958, 0.09593964157630566, -1.6438752406254908, 0.589344282889625, 1.0465296222187133, -0.33204728296705305, 0.3025271036122892, -0.23657118004818, 0.19768829581030295, 0.033674491601715095, -0.09057711928446974, 0.4394080338632385, 0.7151690603701762, -1.3118937191807556, -0.5011692868576155, 0.27572005879590167, 1.3420896843798127, -2.711638655374131, -0.019999392483567215], [-0.46968560441745805, -0.451825766666024, 1.443788197315727, 0.3715720841303779, 0.16518395443625927, -1.0792973839936093, 0.0664608854278795, -0.38707912378273074, 0.41004167276885256, -0.4839674166389171, 0.8146814732395018, -0.11364623445732894, 1.5447278795270456, 0.3712473849403188, -0.8111906140297566, 2.2441562767094325, 0.21382934128832112, 1.6375128867345878, -0.6561038031644668, -0.5450965792157212, -1.165606466497688, 1.8939507623441312, -0.6682648711892535, -0.18801250604578307], [0.1696553820341077, 0.33583993480295443, -0.7368635425737242, 0.19253471904808558, -0.23736870912090077, 0.6749476951672255, 1.2909285398338355, 1.004818773142708, 0.5702267295978208, 2.203718401431876, -0.3668565871691682, 0.09047016185554241, -1.256234132877153, 0.427531396893584, 0.1136393231329079, -1.4160117975007265, -0.34869506914946774, 0.6125726136746865, -0.7493161347708626, -0.3239144750037378, 1.1495024149149313, 0.2892993482860068, 0.2877758453521866, 1.116941486576781], [1.3198382700268438, 1.7428764151060279, -0.6559768726142148, 1.303873352384175, 1.5187314296507115, 0.5236008623016, 0.02399349816579835, 0.42356066351312494, -1.516797067426928, 0.8725277366843642, -0.965081444162075, 1.2395691636670718, -2.2360392465398755, -2.1152107614304128, 0.4939721428599808, -1.4989818826271282, 0.46102153565672394, -0.1644783942147039, -0.38393682125328454, 0.5453103851281066, -1.7495992569073606, 0.6678503052919894, -0.5742449606566447, -0.8572953229363064], [-0.7137641473494742, -0.19653824117703933, 0.512908814944027, -0.3913719419703934, -0.32754037493595084, 0.0015665561620298756, 0.0481861234133107, -0.9951988915063119, 0.4650674752085437, 0.5144750812027826, 1.8100674931830683, -0.8565422948421162, 1.508806454021039, -0.44881670892318903, 1.0227944517590368, 0.18995950063497016, 0.006998514860558358, -0.7280775263707898, 0.6724042820927422, -0.4023237767297437, 0.40606812486036015, -0.3432460124766229, -0.9636608425770479, 0.4639072211458478], [0.6949882837099405, 0.22717719247762563, -0.5875611699297042, 1.4042297047235326, -0.9494166227044093, 0.22762209310424678, 1.3301807667718195, 0.49070776197979266, 0.6060949522332522, -2.0591139915670333, -1.2183025394577243, 0.04672037211626936, -1.94724155373519, 1.5214768070803897, 1.0582152733378878, 1.7645374346435887, 2.1965158093106347, -0.2107608320669262, 0.5316234233210154, 1.18979995702082, 0.786960358199523, 1.4002379888366365, -2.465474007781648, 0.5425769728350341], [-0.39430095099567053, 0.6048337576470626, -3.0539973116239665, 1.0461565524271952, 1.2169442957983807, 0.3902274626768304, -0.4310777657757771, -0.9319456382368274, 1.306324904350584, 0.7330597687684555, 0.6695005102082315, -1.0461192921583211, -1.7376458721023302, -0.1559014559016242, -0.2197828479904892, -1.439567746475925, -0.2224229389373893, -2.0333798980188713, 1.3894500144245097, 0.15106979123884046, -0.6681764539278142, -1.902121834143475, -1.0761139321229758, -0.2877044366919959], [-0.12847240340756594, 0.5076473183727703, 1.2899435169552496, 0.029765745491946938, 0.0030179371402057936, 0.7866643009862185, -0.8124129615684906, -0.12202746618012973, 0.0595589329230385, -1.6434328877514777, -0.2805645121914044, -0.11649907409165793, -0.35077472953354316, -0.11107019991281755, 0.7077327993820202, 0.5116539257107169, 0.08878969531792177, 1.149214194203582, -0.5465626419806987, 1.9861315413082516, -1.5197621744230372, -0.7929525964952722, 1.0811895147141422, 1.536265091082242], [2.2920408225107254, 1.4348334016279625, 0.0053995636110057135, -0.6368478992912222, -0.012435002637166626, 0.08017758620292896, 0.9249302636526036, -0.16315574680983283, 0.8289998306526232, -1.5368503201679318, 3.3007923379186397, 0.9527790530982576, -1.079023346953566, 1.6673556088410284, 0.9325887478005304, -0.9176706174964308, 1.6972235938108102, -0.5359953407442573, -0.0688244508416105, 0.1907629491913495, -0.11003421801115261, 2.0690360157663745, 0.06184253053319248, -0.8749057313693246], [0.5280987361538544, -0.7132030838772933, 0.2532600315479933, 2.3004760048723396, -0.6038308261535142, 0.6227635713358958, -0.9417877855743615, 2.1598390590913783, -1.5185627235822414, -1.224996188210825, -0.35502477729015675, 1.3502259009108275, 1.2895064278502957, 0.34058482650285543, 0.9802230327664049, -1.6229654920284147, -0.16320689592983545, -0.5697497612982492, 0.6630136937209706, -0.8021189953092153, 0.7190733844136608, 0.2724148780327493, 0.23340433202086733, -1.163888045281705], [0.9278336000294272, 0.49542667026779996, 0.05426929985316541, -0.10645839294209035, -1.0059455488560949, -1.1680317070633675, 0.17313256387042777, 0.18829938805721402, -0.9572988914948526, -0.5712578150879027, 1.299426650666369, -0.3704766991894357, 0.006117149800820888, 0.9064497597627581, 1.100217123012173, -0.5447916906240875, -0.9869137332051262, 0.7579801406758597, 0.6153426641332822, 0.3204036527365312, -1.0945322801131576, 0.4685750834934305, 0.32191652331888737, 1.0041750037697008], [-0.6697313868270487, -0.0770657575931502, 0.24340086014928966, 0.9775183622337437, -0.5408184340994359, -0.3768147331050833, -0.3837595592553504, -0.684072708275019, -0.8373291191622793, 1.1867388455132326, -0.8549777805714441, -0.7983916432262913, -1.334762857495826, -0.44338353112419304, -0.47022395868658934, 0.05409613667444262, 1.6288756568804281, -0.9459322950717138, 0.24528955053746193, -0.9772108831827343, 0.32330313357125806, 0.3582956451082022, 0.8095562506800216, -1.7558749634288549], [0.5739178811412866, 0.07763292315825525, -0.2668677915686812, 0.5669130980240701, -0.018538954653849134, -0.844215352129624, 0.41873821929410654, -0.4853524516483136, -3.183013734997648, -0.02276912010462308, -0.010870804452102527, 0.8766932956319445, -0.7468596113677815, -0.21758405120891483, -0.7546281791351056, -1.4721778997398915, -1.0561033066093886, 0.2008317137965397, -1.6694113318709063, 1.0625683264733532, -2.123531642312959, 0.9316710544648956, 0.01600835596228737, 0.604952755956098], [-0.0467280430819175, -0.5655721289362867, 0.24313384305322258, 0.3738814727475854, -0.41430941319903447, 0.9516670136359113, -0.3716534549531863, -0.43178001472802413, 1.9991382062253111, -1.3389152900850418, -0.05855886143756599, 0.863625690934778, -2.1253117206399796, 0.7086739318424264, -0.9782190650702317, -0.9583379635381036, 1.1181618691904556, -0.6619205978554569, -0.3395857016870246, -0.8326967943036496, 0.051310959415899096, 1.9067039426182784, 0.4016295009857018, -0.7183363257629009], [0.2531116673653013, 0.23179220713368923, 1.5584249734332305, 0.9125408127775961, -1.5989640616752319, 0.4321053100187938, 0.7892876915271929, 1.410155697112394, 0.3965526448044052, 0.6648336995537162, 0.05574830089340922, -1.6324917371299725, 0.1777743393252916, 1.1959382903052271, 0.3305567124373792, 0.44915497279011307, 0.23552937766462353, 0.7465609213335916, -1.0197344125495147, -1.0547697433819536, -0.3036835190069384, -0.5278641593814323, -1.1303448543031416, -0.09999779368664523], [-1.0598262198299102, -0.6047051307442355, 0.19988132399464686, 0.23714252112360568, 0.9817992579362675, 0.13631637118826734, -0.43962841120641033, 0.3649902408907259, 0.4067528940483388, 0.39623559872953984, 0.8388954803379545, -0.8533416950176821, -1.730207607790004, -0.09875280115799752, -0.40175177913046867, 1.1294174045179135, -0.222131148082706, -0.14422513632125342, -0.17311428841485685, -0.9446854487947852, 0.869147263503009, -1.6023095138906989, -0.03218977966054605, 1.0654397257400483], [-0.18356720064406362, -0.2994286145192282, -0.8877968446356758, 0.6377622577193387, -0.4287396780199663, 0.1953420018081288, 2.247561529576981, -0.6701060062561967, 1.3646491710926778, 1.8818921648978426, 1.4643617024823297, 1.6181476486305553, 0.9233137236888486, -0.9286966756924807, -0.11812712703219579, 0.14173149322948003, 0.010076342137744146, -2.1375808236936735, -0.4395030405611369, -1.5093697662773509, -0.2247044079341484, 2.0716178763276836, 0.30578262519444366, 0.5169720089057236], [1.467316525841552, 0.5042788431085208, 1.601742020494798, -0.31368981486023606, 0.4556800994499736, -0.7824065151265663, 0.9476302480284676, -0.08482296571432184, -0.2730905102117263, 1.3691983229880629, -0.6006193235076985, 0.5218778721246737, -0.49933161220276545, -0.6924804081430899, 0.8078415774900829, -0.9545722162148051, 1.6244591129638077, 1.10001204122402, 0.08893567426263291, -1.529205431889264, 2.723466010353668, 0.8707976687060751, 0.3594133567528682, 0.10287942959422434], [-0.4742222212158417, 1.298691333854554, -0.2156733412123298, -0.023123076126995042, 0.14429026270209586, -0.8992970198620961, -0.6993367425850184, 0.44972575668310466, 0.6076550733912638, -0.27168638283278085, -1.009994571893306, -1.9168715343231761, -0.1597260984518624, 1.4760151485683706, 0.39935945849512444, -1.431890502981427, 0.36951789129726254, -2.047548018916146, 0.7844079112251613, 0.821422836580683, -0.6409765719553572, -1.8181747933781562, -1.3760272403052138, -1.3743919816148764], [0.7666039856383233, 0.4070940660822532, -1.6034725507024172, 0.43399647977500944, 0.955121407653796, 0.27310343375055485, -1.3096691254662982, -0.36575476242328, 0.6555053552413238, 1.0020238449769765, -0.3840221497615092, -0.035015056079354505, 0.6828837957227958, -0.5873206924363111, -0.7544478762822838, -0.5750389582862894, 0.9300312461259129, -1.1633653105069715, 0.8750850991211937, 0.40902432223714447, 0.40356054662778335, -1.4532322545334253, 0.7125986292187997, 0.8735350575821222], [0.2985242055490919, 0.3901467409855344, -0.1633266415641918, 2.4009320842511355, 0.23098931080592802, 0.3184848562027479, 1.0471719086644748, 0.44423455385875915, 0.15113535110356077, 0.7508045870520319, 0.6225144676532381, 0.3578178318786396, 0.5226540266897688, -0.12239337763136558, 1.1602347902025676, -0.5073156163402432, -2.106209391243606, 0.4036247932225304, -1.576627330747982, -0.3305321309414062, -0.6255491986715316, 0.3805495905363135, -0.20604591442593592, -1.2433641334221472], [-0.3029516328320486, 2.1002477597121163, 0.7633506288282335, -0.5153564944584668, -0.18379594635940366, 0.3048433148649234, -0.010323061442565605, -0.46342348746662715, -0.5128462820341508, -1.2031942951388181, -2.092927352439711, 0.11246728173243155, 0.4644040309803811, 0.8631094440908689, 0.8182515502404549, 0.3010336134310206, 3.133396192583873, 0.7635409211238345, -0.35961331551432363, 0.08745038910614489, 1.400691771539704, 0.12432039316169569, -0.2955077219141151, 0.1318136369961725], [1.4264791465300708, 2.332748435747214, -0.7806220539965664, -1.0371378255818176, 0.7232017485073046, 0.5100384138385792, 1.522306138312926, 0.5000763038350312, -1.688435137138796, 0.49326464006865245, -1.9929132760046084, 1.1860855697707537, -0.3797885623040765, -0.09716953667062543, -1.1663184833436848, -0.21091143314948183, 0.4918949138530835, 0.8888571309322484, 0.3594591748281302, -1.3734067761983502, -0.7168100325086564, 0.26757285305111256, 0.40237110738600634, 2.461610823252904], [-0.278372758177339, -0.617774842173347, -0.060613906334319116, -0.24234328883923822, 1.6813712746334153, -0.034599503867022055, 0.7281367673082587, 0.99791745135954, -0.5733326911768934, 0.03387867948685354, -0.5018336927854645, 0.5873185800865689, 3.029355533563451, 0.7359193014608514, 0.8865927908886895, 0.058120065483468174, 0.13996059050233506, 0.2280212813817212, 0.6439519035148985, 1.0335355414744725, -0.04500775961029679, -0.14065303543484287, 1.0399190855727827, -0.7498191817181188], [-2.0836325806209817, 1.3487239594132867, 0.7492202616638705, 1.3114568055184974, -0.2281690858793757, 0.3727961704895882, 1.0305645948308406, -0.3650828116486294, -0.8833986658610142, 0.036837070392630636, 0.8862380517521177, 0.0669284152859412, 1.700239910435019, -1.1927546748747795, -1.4649754187528095, -0.7166827724299379, 0.7458935386098078, -1.027256660052312, 0.46710105771699967, -0.706520340816581, 0.5247103714370049, 1.0793759780219974, 1.7556334572558494, -0.9686434323061189], [1.0686599525731315, -1.459548352399498, 0.3643290165115876, -1.2887960766702564, 0.32370878638189027, 1.209129664954047, 0.17091092652798462, -2.790157533416715, -0.4313369187571108, 1.5991124355947275, -0.7999688825424701, -0.6110887218124891, 0.6874709705416766, 0.8130879159396242, -0.1751422068076395, 1.135945027346082, 0.4353942526794215, 0.7627144691634933, -0.597640651949397, -1.0478783903049511, 0.5541180463099066, 0.37166749253842096, -0.399834439610485, 0.9232578737178226], [-0.4807759298080271, -1.5157368368960058, 1.1506576786206346, 2.2607487058096516, 0.07590841060852142, -1.0763369268815346, 2.2783941624095343, -0.7206545468638367, 0.08091058093863346, 1.4012435207671232, -0.44420234158186306, 0.12533127015631526, 0.20714028369644819, 0.5262957914542615, 0.9863496380625507, -0.8839832732664775, 0.43679203532776195, -2.250288136554386, 1.1978573991288526, -2.2028577363513655, 1.6767730713015967, -0.29371010181363466, 0.5493592202278124, 1.524813963096036], [-0.24004962669201296, -0.40162378271625293, -0.8697758504575311, 0.27976477334846234, 1.1519798106433377, 1.1443137548034947, 1.6650876545265867, 2.0737899021502777, -2.1905961920445476, 1.0146732139523549, -0.7228467381343687, -0.4255077042761348, 0.029843133195988573, -0.38921070920208495, -0.22437593731593597, -0.5812627905400003, -0.5320609626565832, 0.6509853990108322, -1.653416557739048, -0.4010372109416701, 0.44880659422218666, -1.3405915061909304, -0.7136418830384396, -0.3852039392134953], [-0.180960282039645, -0.9662381651661807, -0.40948862366693406, -0.5281947182385995, -0.12464328666947921, 0.5200310450833956, -1.2906988850574854, -0.44861293738507935, 0.014371172287285086, 0.6164541419013735, -0.8018464696418677, 1.7055161258521967, 0.7574123318524834, -0.44323527137189633, 2.003854778432155, 0.635180087231751, 0.8204910021691195, -1.7776795454118752, -0.5554699189514896, -1.0248414430067136, -0.6359814310003568, -0.8805668670850171, 0.3147249700431318, -0.21811132024771787], [0.20974838749220964, 0.6677652910032341, -2.2530417798989557, 0.3218894772234904, -1.7228900353140582, 0.3194266905583575, 3.507697995142402, -1.2249671337068342, 0.3405637776978981, -0.215154386284811, 1.994067372245833, -0.7637548851301992, -0.31251639841379747, -1.0167800860057907, -0.31292192518291234, 0.31253950269673036, -2.3544868511742663, -0.04286309651157938, -0.669089151236866, 0.8219287406765386, -0.42545767813885915, 0.09460787286860628, 0.9255475010763361, 0.25020753810713203], [0.7892323355077485, -0.22748433710272106, 0.34794218481990363, 1.2771081966152065, 1.1147989292022338, -0.8845668302526974, -0.3400047662313393, -0.3010312308779096, 0.8283025790537135, -1.7606962007660352, 0.29653585904029717, -0.12788759248399528, -1.0452011894010131, 2.1148354458799483, -0.4862211402501953, 0.11808599382347516, 0.133261150451066, 1.2461675612864953, -1.0322826270542467, -1.097679397471496, 2.180143767530597, -0.3648060251178575, 0.9612688793295097, 0.3531316781790999], [-0.5477291269996603, -0.35554981776481553, -0.4616983227304834, 0.010445478229776671, -0.2308256614709281, 0.6818474836549379, -0.7169240621018105, 1.0844069056855177, -0.48319233731117, 0.013990466548591004, -0.15178583062788728, 0.08589219822522931, -1.5625984261815786, -0.2526117450009964, -0.19291591120314522, -1.6454647036320842, -0.23501348645763273, 0.6658349850044779, 0.421979420206901, -0.18104757912242728, -0.3710234853254937, 0.08041103431468823, -1.4019332248852532, 0.2653735930074012], [-1.2035680623676377, 0.23588336677362165, 1.1496898226245325, -1.0798826987883527, 0.5566875803206417, 0.8643598597626094, 0.014342060232440132, 0.34796180695939205, -2.193457911116607, -0.4885395369546629, 0.737578031813191, -1.1092042026061761, 0.14307323849766085, 1.3478710679672374, -0.3962314331856733, 0.019580808727374124, -1.393082475857069, -2.547858711862442, -0.8889754597650709, -0.06952352051011201, -1.5954354061842801, 1.7827699980711877, -0.5190955736113646, 1.1050872853226839], [-0.051621685581065356, 0.1377677068976648, -1.5055005753948822, 0.21574156853578053, -0.5949749590994907, -0.7172646748696043, -0.21913631731808936, 1.2822478836322901, -0.4541908740505927, 1.029479308388135, -1.1450165457726977, 0.7598955391038991, 0.7445058357055491, 0.9587429530716173, 0.21362936499504911, 0.7987144996761673, -0.550856519592955, 1.4842238080770846, -0.7529014076337723, 0.5413784272672254, 1.0930668900746892, -0.06235636565213767, -0.36033531270800484, 0.33612604988226913], [1.2185973256628888, 0.4178548280478107, -0.46313569333073434, 0.10141036925663273, 0.48530872543349707, 0.11953411896829703, -0.04746663106247844, 0.013974937191694781, 0.12911830777673075, 0.7660336904193735, -0.23457326920899102, 0.03904428783130607, -2.469125988511469, -0.24568986156037553, 0.8365321484491076, -1.124090641392961, -0.6531403512056485, -1.5024081160147547, 0.652337716545667, 0.147918394898621, 0.7529731473134337, 0.379425141949202, -0.11107145255201516, -0.20579281679631412], [-0.40712359649149765, 0.25806055560373053, -0.6283878169288845, 0.836584676894878, 2.47552796632666, 0.04083759488203723, 0.846193889191482, 0.6494182809105888, 1.0855954487695936, 1.6586987819427956, -0.23906214335838186, -0.7431037045991237, 2.5195438209593677, -0.37106362826565503, -0.003156538202976424, -0.4245204024433321, -0.0068945598715165176, -1.9592491232340081, -0.11059547357777909, 1.4598018236483032, -0.23889965715075798, -1.0003775491617681, 0.5673942833415285, -0.38189051013935693], [-1.0573715365094547, -0.18373969341211716, 0.2710899346431932, 0.5891590718010745, -1.1391819350633048, -0.775234791808246, 0.30544548357423024, 0.7030922067518438, -1.1733306937438654, -1.7527847948289024, -0.9628555422303237, -0.13984670990671028, -0.21637723914019447, -0.16366297571123276, -0.47044777388216924, -0.805062898324533, -0.6719132122143558, 0.4018997454448641, -1.011481403173505, 1.1109448522082637, 0.647411557717827, -1.367257893575897, 0.2195411407549441, -0.8051109943616708], [0.21664057774374865, -1.3569503011567372, 0.0022372241150462385, 0.05113453743234471, -0.5243515443508625, 0.8415407451729491, 0.5382069423983675, 1.4421073659339534, -1.5388362995667138, 1.527655984619193, 0.8374029322939848, 1.3882200809272587, 2.07930052257734, -1.3424915386389278, 0.7485110196525617, 2.189857415728781, -0.5519368769906744, 2.247448645692057, -1.6711391567565264, 0.5826672299291661, 0.5001581242496077, 0.13278130099758104, -0.006909347861839677, -0.31568548035988214], [-1.0773732619227439, -0.7980914475768544, 0.9877309697611154, -1.3759029932632942, -0.23206157271142916, 0.5209059471142256, 0.39516326484038033, -1.2955965329723498, -0.48219664990991606, -0.5389499925633414, 1.2971595493183565, -1.7423811675898018, 2.0300215949314766, -0.0030425215531919903, 1.3420835382633212, 0.9736426746339459, -0.32241896297900197, -1.0433541915085027, -0.6810426171223043, -0.4635845290737319, 2.055521388057254, -0.8082304176310887, 1.7245003032146893, -0.13513060289557063], [0.21422660600876942, -0.5332388217257525, 0.05990179510203272, 1.3256414077037277, 0.7655188323470477, -0.5277855553574553, 0.1726886506038574, 1.294620249353546, 0.8314623405505134, -0.9220057342585103, -2.1867738706320474, -0.38454280395138984, 2.3338093865930096, -1.8431447891322474, 0.3610949566398092, 0.8323890351503537, 0.8972892039807906, 0.14510040296169496, 0.1271448229266263, 0.04028307579240929, 0.12918056195295202, -2.5281644143695137, -0.9474359650609508, -0.2698633715706646], [-1.7026286382922888, -1.1722995313780182, 1.6655303830266897, -0.272968826357327, -0.6136203483941488, 0.41962259268639074, 0.6096186114563538, -0.7969551890706479, 0.7982166136628301, 0.5795935802931124, 1.958122385813514, -0.5222389866537069, 0.21340541879235175, -0.2735385995911639, -1.2412053819821343, -0.1947163434893218, -0.6269960732389717, -0.4922501764698966, 0.5507026787613589, -1.1356554699435855, 1.2984638918404234, 0.10937157681220579, 0.5105373938623528, -0.7191275703768052], [-0.6973916031040259, 0.3073225765965408, -1.4570058722465906, -2.4189222246378503, -0.2725855051204209, -0.5727224021361702, -0.5582411926989288, -2.388721351010082, 0.3784946096702237, -0.608623573452927, -0.8107655064365742, -1.1362236903390597, -0.14983421273441705, -0.03622078394232799, -0.396258031893381, 0.13931481424954292, 1.9953112113328422, -0.16187365071286905, -1.1101472187637795, -0.35233280687022117, 1.609884173531435, -1.9999088138818915, -0.2164522471598723, -1.4281403723805877], [1.7681069577294015, 1.9960683101437382, -0.022907782733506635, 2.153365888075115, 0.2302924956257196, 1.0774846995521663, 2.2045036935525735, -0.7743355139473044, -0.8238580856470491, 1.0608664202428995, -0.7015110302172567, -0.7908186231918759, 0.5986991909887681, 0.9732914655212815, 0.5562557430443253, -0.9519882295308584, -0.7553318354888118, -0.8952510658517225, -1.0201585233285906, 1.574608111859659, -0.12139548069469284, 0.5103147008596274, 0.8809080150402258, -0.7118235084882452], [0.699968495457677, 1.680986560504464, 1.4437821216994493, -1.6838219697307955, 1.7007918850098591, -0.49769553686807744, -1.2486475220508428, -0.516654048529407, 0.9849617455985084, -0.5037655161613164, 0.39959750270499367, 1.7606743411115446, 0.5922836545282361, -1.0816232662309688, 0.22715848127484156, 0.2395829705985407, 2.4726603081781375, -0.21871335746301387, -0.7947915920693253, -2.363197457374752, -0.9577724702536505, -0.6021764355707578, -0.3145522027533768, 0.18753946077203965], [0.9453862230856368, -1.4065033344536162, -1.1006234414366094, -0.9248436595200948, 0.21092024216748886, 0.005530015469113656, 0.31450812656626753, 0.31344566447286576, -0.4535700603461362, 0.9685618617054701, 1.3141698595901634, 1.7092627762716126, 0.8947472318537829, 0.38714670068543433, -1.5919734289510277, -0.31488901910458283, -0.5122305530630724, 0.013033253545901857, -0.4589832437336836, 0.101871978716996, 0.5278781916727562, -0.3140118005503624, -0.2119365698241706, 1.2050974434213613], [-0.9211391319837452, 0.1638242802517684, 4.227430356816453, 0.25393464487950784, -0.12073163954139654, -1.6717523074786558, 1.6676924785460827, -2.2004186125612994, -0.4968949506250449, -1.8883591763625565, -0.31581211531728687, 0.6063554007894242, -0.024706157481195947, 1.4972158276772507, -0.2537643919465563, -0.2671959092061038, -0.7583996585010906, 1.33527674268022, -0.04686468138635488, -0.8147116106578312, -0.14733792556468028, 0.16988319759118234, 0.1793705733003827, 0.2544577813261739], [-0.6728872685684449, 0.598701369037019, 0.34292841196506074, -0.5602984448305133, -1.8879328563251367, -0.910443339697802, 2.4699819797299174, -2.111961519214671, -1.5229269945650994, -0.4366909968031733, -1.5953536863174125, 0.6141721397067202, -0.8964302229620068, -1.431375703317837, -0.46785710564138633, -0.3270797154421978, -2.076987676623398, 0.2614262262324058, -0.7455465984978291, 0.5445211857005441, -1.5244842593957353, 1.4906112091356627, 0.947848277560119, -0.40672581895202675], [1.8193137904055632, -1.2650477613563613, 0.18670752733328658, 0.7603930180678108, 0.5596742852645816, 1.4581276006052473, -0.40885533557366327, 2.4389946375474088, -0.36133039603861344, 0.3904624585720959, 0.8063448546016223, -0.9433741499280534, -0.6597455111968338, 0.32242462246873965, 0.4630552295642429, -0.5779633655615474, -0.2791850021649234, 1.532147974939211, 1.8272678050468223, -0.14148323023737647, 0.8910296610082581, 2.0674179190188715, 1.1346125053218445, -1.0115621447742988], [1.3715828295615333, 0.07232471382349502, 0.7498641636745339, 0.2501589371751172, -0.1468274474410966, 1.359811604008201, -0.22219420884368107, 1.155670074980757, -0.7825447516418333, -1.4097845036625993, -1.019200958937417, 0.6989257086051981, 0.6294205609385957, 0.4581727614808456, -1.6260735720761943, 0.3892022976640555, -0.11669470266550298, 0.4563144022461014, -0.20104992693836024, -1.401549200218241, -0.5569287613249105, 0.8417302214746699, -0.9105496899031139, 0.29751681423425197], [1.337817129351609, 0.362722563916287, -0.36246917958801494, 0.7738966415931782, -0.4219694192803232, -0.4787780084751409, 0.20283647995002071, 0.6732098027907707, 0.3272998321672493, 0.5253882138729472, 0.5148389370384963, -1.9760773975931785, 1.6612332973060715, 0.0388845140081033, 0.7625085403125688, 0.07538605900531177, 0.5609515698878619, -0.7092206571514063, 0.3669491098905676, -1.3199540493597341, -0.5726724512978314, 2.1581541814783987, -0.33416343601222914, -1.7877630974415972], [1.4596308355743175, 2.2067677008248223, 0.7940897232791763, 0.26859919363248014, 1.4145048952255659, -0.5606321444751925, -1.6529726297092258, 0.32005826421823746, 1.3410997550895412, 0.4602909874192622, -0.08585324332034783, 1.8529670010408867, 1.878406569034406, -0.13053958406729232, 1.597197582735912, 1.0019816371095243, 0.8106373859787082, 2.201228641426039, -0.8401351101644537, -1.355941039292203, 0.30834495335022044, -0.11580341611302453, 0.719425635004546, -0.2999100618807065], [0.8833523769846332, 0.5535373376594948, -0.0938363500047262, -1.250939253162483, -1.0905001157864513, 1.8121722279165535, -0.4497370955136667, 0.19309271401362718, 0.5589605962105021, 0.8275096148219205, -0.2574430258701196, -0.6156214646533569, 1.684213101929133, -1.1024828608997002, -1.0024619320182369, 0.9923506565304709, 0.7998599651620527, -0.905222366202789, -0.18984606050917668, -1.4918230812277418, -0.7053095256738465, 1.380461919135323, 0.963690315081868, -0.14855060677244256], [1.286615113661114, -0.8538141405542053, -0.6641139078232273, -0.9746399525644784, -0.4957316712424546, -1.157321544144802, -0.25181871308021675, -0.5508039096398631, -0.6661194370924955, -0.9731918016920152, -0.5317777458932351, 1.3155614407752145, -1.1002917440286404, -0.6080352110272292, -0.908570095590331, -1.1707933552511256, 0.5745928869605188, 0.3879721605593805, -0.6058795171996717, -0.10077491738692369, -0.14728926776048737, 0.834824108654477, 1.0476613848979814, -0.21942922120969993], [-0.7628088779315441, -0.09809542091713476, -0.6206120096249904, -0.5876375424146898, -1.2188538575965961, 0.3156466386141051, -1.8974447172140965, -0.6551102436771697, 0.9281910709698092, 0.8223724658164093, 0.5053276762952529, -0.6162058271674099, -0.20360727553080904, -0.8595730763582181, -0.45020611384695236, 1.5416598778107615, -0.2861808324081317, 0.9985931501767833, -1.2306053494504972, -0.34400057871056683, 2.2175274380357854, -0.1370201720887284, -1.1677465839855476, 0.272686577493525], [1.0830058145588919, -2.3005190107084372, -0.585613029671986, -0.763456952143213, 1.427540589550914, 0.3219122425375191, -1.2061841942266323, 1.2896800371910484, -0.22542003600405516, -0.18862496000242276, 1.0675036100281414, -0.1895710959373205, 0.4858098968837718, 0.9451995669302252, -1.8200005933643892, -0.5319397225200428, -0.635831831263142, -1.7180030234866335, 0.3345242324888518, 0.7204100420841822, 1.9064169297660325, 0.5099940915804543, 0.6606619193975883, -0.5613943416259816], [-0.8934786428058095, -0.5482939513473826, 0.569341173274182, -0.8338477597182296, -1.0200584895759843, 0.2295692877532972, 0.5392333180588768, -0.7924900900474955, 0.12431763190144217, 0.4417101682118543, -0.4362256989418831, -0.9902355561376268, -0.38030422073232384, 0.6255942891182527, 0.08467582423348366, 0.5359426656712137, 0.545050302798111, -0.36456298110505725, 0.1138647618272688, 1.8388083746395298, 1.2512675054302216, 0.12997155322909598, -0.642874253295859, 0.7296197418975943], [-0.3077694450596935, 0.4180139857088657, 0.4582070975053456, -2.0322721906639902, 0.6745048759186961, 0.2722704337732227, -0.028867003348801747, -0.05044036535127233, 2.137898166533645, 1.2375024454941677, 1.5333546798178483, -0.8837428588370777, 1.1988053225313162, 1.3633778051008498, -0.312647401787917, -0.34563043498535534, -1.942404814589317, 2.57256582133975, 1.156837415938752, 0.76905122042653, -0.5574384987415486, -1.2221371032518193, -0.5777280163119387, 1.2687341380886308], [0.42571305390280884, -1.2306250543392683, 0.33892780438514586, -1.0544798679137914, 0.12392320726102504, -0.7081584038931447, -1.1471710968956523, -1.551893350889367, -0.3446609331686954, -0.347988530429895, -0.5805574957077938, -0.06999144091327264, 1.009492774639443, 0.7306484485725802, 0.6637984041818562, 0.8882649803441586, -0.46329594561386694, -0.9982695347702284, 2.5158330054027345, 0.5188701476385053, 0.4061084719127811, 0.4204589725776256, 0.41799693883332373, -1.1311084211646594], [-0.5383696221301779, 0.1225402248494846, -0.5381166275836019, -0.10216305052654104, 1.2080332490969874, -0.03336867561652606, -0.6055518223913511, -0.6399087112231435, 1.5120195618014745, -1.4713376404098846, -0.02638552667056649, 1.8102037813067062, 0.29690508094821205, 1.2226413058397412, 0.06635738077093002, -0.09317912513738484, -0.7939352229976299, -0.40690587108766635, -0.0972291859723592, -1.123234151636381, 0.540683786837255, 0.12059987007383856, 0.12933970959936752, -0.20936298505642445], [1.1909182958666122, 0.2477262959937897, -1.228084776348987, 1.2004446279382441, 0.13136667324655094, -0.9410660891686687, -0.2968683623879675, 2.3269116330349897, 1.1104005896109388, 0.2245086975226785, 0.6201253370586218, -1.0371037647561665, -0.12672658096775757, 1.2479495202218942, 0.014334331998936018, -0.031244058107754026, 1.2311887824233692, -0.7982029325674053, -1.1232158406322093, -0.7813814176374352, -0.3017169789962604, 2.1955373739581914, -0.1393299286474202, 0.04287188368649079], [1.6417414276800946, 2.22671750637918, -0.5902896008361959, 1.1319256139673626, 0.07902559353152554, -0.5922453868240821, 0.7275028299878713, 0.6922909027396831, -0.46273777193201, 1.2036288886306594, 1.449643371230378, 0.41588210566756273, 0.6717596686571757, 1.4690748000894231, -0.6534344578518598, -0.8427773226770265, 0.5363314195924285, 0.9252632371854408, -0.6825676684855442, -1.1771543656335919, 1.4001187032750217, 0.055228283848638114, -0.86498937653614, 0.9065751341849471], [1.15446552463198, 0.13636785324470962, -0.9608916262869608, 0.38801291749278727, 1.3221540702356553, -1.0268494150056242, 1.816064584175191, 0.45104569690372687, 0.06795291055484397, -1.3517737620886259, 0.35376815542403917, 0.4417423790411225, 1.4159040376116827, -1.0697815363184238, 0.2758409888292104, 0.8066117205559344, 0.27086899643599577, -1.0753080546636482, 0.16858496014073726, 0.004740883747881863, -0.23738158425085937, -1.7010868353230078, 0.2661593112127718, 0.45214131062370905], [1.0920819651985794, -0.327838525616037, -1.0408484335425674, -0.9538215913895303, -0.2522011098978189, 1.2314357950384769, -0.5789262774465003, -0.7968302361741348, -0.8114491981958523, 0.07447382257133975, 0.87130598242028, -0.15472680261443986, -0.30391184021247764, -0.06606515487484796, 0.041158867990829365, 0.5353861565517659, -0.44746836668981776, 1.9626632782360027, -2.044687281901513, 1.8836485336592832, -1.030216156843786, -0.6068272894848169, 0.05191248310474895, -1.9259597096019492], [-0.9665344277802692, 0.36918489836947965, -0.027244414208718405, -0.6687397616375055, -2.0918241436830254, 1.4758648336148077, -0.27980715909615733, 0.7975847966211677, -0.2052369391311845, -0.09232372498449605, -0.8083611293017142, 0.40591202493299355, 0.7051294428618102, 0.6082303057957419, 0.518224832672317, -0.5411513743510057, -0.4368132459945918, 1.6595030552609056, 1.4330704479256942, -0.2703016268087311, 0.12855021096153668, -1.851078690357459, -0.5452547203323517, -0.8498203924162493], [0.6418522193427245, -0.2750635981210975, -0.5756374480305514, 0.408906412386354, 0.38695588834160877, -0.6739593547276888, 0.8633412288593204, 1.2189128857048328, -0.84554686196015, 1.2164854099441913, 1.0883728481626416, -0.17711261407737616, 1.287343625456949, 1.2198313955985192, -0.7245948145541419, 0.7794445857577639, 0.4738024810218123, 0.3699214505741339, 1.1774236953904396, 0.2662409586971545, -0.260339756179616, 0.5661688068129768, -0.021138181658050707, 0.42645792979856395], [-0.8101905533528261, 0.013162169144457536, 0.5445527788062274, -1.3033341432148888, -0.1879152655470929, -1.0730483364233587, -1.2839803465370005, 0.1397528014533285, -1.6169115985188067, -1.1067217187016307, -0.5513785002240739, -0.4102297738962517, -0.1465393417394343, -0.2363223519148349, 0.46741538783067593, -0.8775785295719142, 1.7744590864628287, -1.0778075987694964, -0.1317908670156033, -2.1987342215688193, -0.346952432878877, 1.5471574156353576, -1.319906464858813, 0.13959619389702455], [-0.2909330220955023, 0.09237707176192977, -2.391899505285353, 1.455025811482372, 0.4851547459707943, 0.31881494702591723, -0.7319449313733524, -0.5237860611268532, 0.19075302846426018, 1.0641883256483813, 0.45271049167940636, 0.4157206559884802, -1.7055383721119313, -0.17514111708811214, -0.7220389345563187, -0.73217746562909, 0.8524256262405796, 0.0341991132337313, 0.9675559151696796, 0.9279196832548648, 0.21035321458681902, 0.5106135383116224, 0.04273052040041164, 0.7454427887255543], [0.49020998385614345, -1.557005384222758, 1.2710095972140527, 0.011587442549613636, -0.3606314675148799, -0.6997188367466598, -0.8143426053970813, 1.3866711557783422, 1.7644473642829726, -1.2965491966885023, 0.78589864101678, 0.4418811162115433, 1.5102691680301097, 0.9352065478547438, -0.17907250351385035, 0.9154015179187464, 0.3162423469322228, 0.20209381515307923, 1.091298586265784, -1.0500385081215158, 1.0649532851501884, 1.0571274150122671, 0.4591838709219105, -0.29094830220700385], [0.4056819892466634, -1.3652909351375115, 0.42745051008483154, -1.3514652883670177, 1.3341558477347966, -0.5216418025962567, 0.31261773591139846, -0.27568238822949787, -0.34558019576402565, -0.697058671048017, 0.2341229588770494, -0.03637875628706997, -1.0525106591856863, -1.3680591925505001, -2.7462109907452303, -0.8078980487710334, -1.1917752335374978, 0.3985938632075648, -0.8585550783461098, -0.2911991445829632, -0.17271436570233825, 0.280832524858673, 1.0104688992714228, -0.04682163863740002], [-0.17313662312098793, -0.5959677206209216, -1.2229198321983885, -0.4364553174733928, 0.4068789793917459, 2.2321778891346473, -0.7480687981998008, -1.1169159100480692, 1.5364735927716593, 1.6510454214122643, 1.356722648701809, 0.25321132798444573, 0.8369216769286817, 0.9352363482663278, 1.209720167823285, 1.4526347664815817, -1.6963590313123942, 0.07339993052190201, -0.4820294164339813, 1.8975090714533878, 0.0730199578348069, 0.6847211525125306, -0.5409576563694669, -1.8625435680879006], [1.0327654346624475, 0.3223419121639637, -0.4985853660207426, 0.7034534860518441, -0.2314397767380855, 0.4589775139904767, -1.1187924810474243, 0.08345350894981915, -0.32972807489217004, -0.5145287199465272, -1.5438252168661986, 0.1626225162460707, 0.7210754397275841, 2.057585127385598, 0.25671065922558234, -0.4220511057432161, -1.6339443136839256, 0.6848416629830192, -1.7172384082980852, 0.4193687796456046, -0.2444661753440934, -0.0730616156260664, 0.5478256566515464, -1.0217749955185373], [-0.6013747235775185, 0.5591699783500643, -0.8603028865690738, -1.9238111859547649, -0.9226036081192309, -0.24108926941085287, -1.0676038720485113, -0.047782721128756644, -0.5705949617428838, 0.23986849412825473, -0.5771946055232055, -1.945598713858877, -2.1288937660300435, -0.22173435651163778, 1.0868693180116795, 0.2866750533180766, -1.5783260094965796, 0.7394002549297902, -0.23013141825169964, 0.18121754362908488, -1.1191200947882936, 1.0166103658751933, 0.1794277587309125, -0.4120688986109882], [-0.991214435910383, 0.8884134900070376, -0.23103368822732, 1.5222250149449283, 0.25088119278809556, 0.3867470192059298, -1.325430381705282, -1.09717300900419, 1.0225348261489526, -0.5343430026917788, -0.5770891257032768, -0.10269584915086989, -0.1370383299375294, 1.0034803539501238, 0.31496889949881024, -0.9102206572443566, 0.36444900941290637, -1.7734117258117685, 0.5907422069657847, -1.5718779043094977, -0.2760338725410283, -0.5304817653627472, -0.0010987244993696324, -0.5923319517672682], [-0.964706798134288, -0.15277035501361988, -0.8568781179682791, 0.8560486652846727, 1.416483802441976, 0.015442890502090068, 0.7718774963728211, 1.0915259677851905, 0.3579075756462251, -0.14039644785358005, -0.8504108959935491, -0.20736586681849065, -0.3375671925584274, -0.34113655710748186, 0.4489084273863797, -0.6529551265613703, 0.6905317575001483, -0.21284681426255034, 0.17085943687513247, -0.926097517420014, 0.4458433792143532, -1.0734059533962157, 0.4814479900187865, 0.174848919460832], [0.5439681568142523, 1.7017138386583872, -0.49056771190619275, 0.7398544064395174, 0.20078721544773526, 0.3919068159357837, 0.1660276589160976, 0.6425497441892268, 0.19767342184758102, 0.583035040825033, -0.17072893071899725, 0.18185408614710674, 0.21948037886096008, -1.8380797804668818, -0.4782484626657813, -1.4191521250233463, -0.6390771404594345, 0.23805115075815633, 1.382999946204749, 0.7905575459712688, 0.5357273637796334, 1.220285036095606, -1.386454413130034, -1.6154526965705895], [1.2588263066308758, -0.5659689818997597, 0.20343629687328268, 0.35494101714215887, -0.8337670923621983, 0.006953217638978462, -1.8548183315881424, 1.2229111531796746, 0.7349910943164673, -1.1389023947037002, -0.9424933869713994, 0.32902395519341965, 1.0266665551169027, 3.212292810717882, -0.30980058162588714, -0.19977281986031112, -1.1504110821388331, 1.56709253270896, -0.5136824205037815, -1.5216785936900667, 0.7494335423521248, -0.982666220228694, 0.37184716616144076, 0.9634677018188801], [0.03667970861123801, 0.09430771274076816, 0.04988673237066101, 0.2119555556027865, 0.6336249835889498, -1.4635331033209238, 0.004800233071648641, 0.7910384014706376, -0.8808956005880727, -2.3295433929864524, 0.5422466876186087, -0.763945606016457, 1.0468867885402342, -0.8889553523419361, -0.07069787850271599, 2.459669608320475, 0.17661292747027138, -0.5235589337274406, -0.3984778723132336, -1.585336125198933, -0.10483024584183558, -0.8921496996327092, -1.3879643640940444, -1.1009775945812428], [-0.16922587964623712, -1.040672590239278, -1.0208413408538082, 0.40689299963946907, -0.22629297295311795, 0.04771257461355749, 0.5859021845036474, 1.8299564486224515, 1.2144964892486605, 0.10429024187922674, -2.766422188377666, 0.0016843711086646609, 0.7088935631126636, 1.3296918771377817, 0.19107647973215264, -1.9607328317728185, 1.4572558588754017, -0.9315997167347815, 0.7332853833627831, 0.22970980753586195, -3.1117872800773814, -0.22257694679997164, -1.29886149768427, 0.8901136040448595], [-0.9023089301716484, -0.4750518431305716, 0.8396067785790089, -0.5537162893246589, 0.8107483111599926, -0.48720130127635375, 0.2827192329440699, -0.5649985862254239, -0.2848429521413326, -1.2724761413400736, 0.027005210733033042, -0.5739196775015567, -1.036049125340404, -0.03322342023109135, 0.7647844932221097, 0.8556492260097798, 0.6019894543896406, -0.454861935212322, -1.0479967035299214, -2.5074011041937094, 0.12484197271407582, -0.14907316367430024, 0.13939268610960692, 0.055241543806055775], [0.5298698405694574, -0.3619922822084025, 0.9561082603168203, -0.39234450716557934, 0.5662324223569024, 0.7326181424877094, 0.06542888008725622, 0.45257874483093424, -0.6263373829952493, 1.4318170857015329, 0.3107878549729699, 0.2751952649083593, 0.10181495446167707, 0.21678022562039617, -1.6371087411093177, -0.9996575346903818, -0.11080468564415796, -1.6930478430883416, 1.3209406538150021, -0.050094200833945966, 1.3218147102304854, -0.8633288380298899, 0.36483528664850384, -1.2922866296146565], [-0.6598512745722748, 1.567895771790477, -0.12115843040236494, 0.39596298774817584, 0.4999922923544414, -0.4404794360570097, 0.508489891629993, 1.4273759576162308, -0.07574871908883474, -0.8534294235697659, 0.1722706997161724, -0.42682923916745613, 1.0669263603444903, -0.06177076723630554, -0.2542020447556518, -0.6279501482350098, -0.2344208269323305, -0.4812892519780188, 0.060312758528155735, 0.5503804204494307, 0.04911087106471471, 0.49930332510357556, -1.2889106079494983, -0.6688872098428147], [-0.34009962336822, 3.209081473540065, -1.32474879095224, -0.24163245400290745, -1.4373268289824244, -0.006836738742411094, -1.3392530416362314, 0.8763224973492186, -1.176486068683015, -0.6686271641975023, -0.6463654706876725, -0.09239602947454692, -0.47334172014868187, 1.7109268448453085, -0.3329204350128175, -1.899955694708643, -0.09913885143826864, -0.5406573622820681, 0.18824517802684737, -0.766803380672413, -1.8539205798095313, -0.7024161272843772, 1.124546867658366, -1.4515513562085751], [-0.34287762069571565, 0.13192379571934315, -1.0272981091831521, 1.0298408811746222, 1.0414244200027736, -2.038146068817757, -0.7633788472081435, 2.544061747358598, 0.050178650138341815, -1.4399401646468444, 0.5870367598057952, -1.292086246139444, -0.4014231929915546, 1.551389826669913, -0.25649756605571294, -0.46420783667720145, 1.6311299503789332, 1.5328295619251104, -0.27184601644731343, 1.823347059640342, 0.8683469972182803, 0.8316146810746737, 0.71113392688129, 1.7087584536919378], [0.22977377540533372, -0.6062324922354351, 0.22937674032880082, -0.0012259823598868228, -0.042537432741727346, -1.054558398509082, 0.27419413581974406, -0.32157348180687306, 0.3131592140916787, 1.400840548221025, 0.7072761905506408, 2.0412691709704887, -0.6675904701941, 0.2926817405030877, -0.30139574329577, 1.0137248468509585, -1.4566482791918218, 2.0824655279062125, -1.693772225717874, -1.434033047145408, -0.327324206199668, -0.3406289076309891, -1.376440044106663, 0.5536745892015104], [0.885744121654055, 1.4446746252990212, 2.142234254139384, -1.3003113195357499, -1.0549168891458667, 1.0005119977856387, 1.7886014425706318, 0.7440741920086957, 0.31638776338229363, 0.6448183580902491, 0.2427072235439166, -1.5913223922146182, 0.5482053754899718, -0.021566012279849795, -1.6161211368124344, -0.4516575001402206, 1.835640187236001, -0.31735848424341834, 1.2847437194132993, 0.02583944748732327, -1.777011384569069, -0.30385685450252947, -0.9116562808020948, 0.7271659778462506], [-0.13400143832193365, -0.19597794327174065, -0.7835292249961655, 0.03720753252634759, -0.4297751147469192, -0.2608262287301199, 1.4039864593646276, -1.468595979175974, -0.6871537085904578, -1.6431371711787564, -1.5220592222761264, -0.1699867955526277, 1.103634628189881, -0.851053799324798, 0.48498912609043293, 1.220773209105553, 1.6948325501611405, 0.23340058746408282, -1.3401507900788527, 0.9036787882617229, -0.049168277914459914, 0.9080201630921209, -1.221321148152026, 0.10542830939376217], [-0.4223517002916668, -1.2451436076507885, 0.5454839503560583, 0.929796178244169, -0.4654708195701311, -0.837920308399353, -0.3340538336836821, -0.469495868578907, 0.3703601028641116, 0.30205292048408255, 0.037905296104565965, -0.44475590947838545, -1.817813489660816, 0.1546271033663688, 0.78784262559382, -0.47800922578040306, 0.4582709207871532, 0.04012589491288506, -0.9616643108583224, 1.5099678258289344, -0.6434343229363209, -0.030475251044137754, 0.5082483582151696, 0.1679243458095654], [0.5351185335143477, 0.7132025372031053, -0.6960467268548949, -0.5009738862447679, 0.15250562076027024, -0.942188126571601, -0.33356112833977347, -0.6820018804838895, -1.1839855930029348, 1.45581490252161, -0.3588545223117069, 1.3272895998034697, -0.35773420677596324, -0.44890664368441807, -1.523460749175804, -0.08122961508772795, 0.16844571613188056, -0.7484315995733141, -1.2800999064329872, -0.8739017141311453, -0.8791170483810349, 0.9092815127731476, 0.9595445209873215, 1.4861914124404187], [2.0789894485782203, 0.32619906571856044, -0.12074561685012616, 1.2680274412507226, -0.11153474711499999, 0.5972881733140913, 0.9391522199770227, -1.1840440152139904, -0.20206800058739216, -0.7436699776774979, -0.03707341955120694, 0.09337549317613865, -1.1646589071521856, 1.633244119576228, 1.5866106199266223, -1.1904727009241414, 1.369034679344393, -0.22258589333937856, -0.42340617344600595, -0.31467521061656345, 1.7573311808016514, -0.7939568959107979, 0.9708008526524277, -0.16940584124465038], [1.2357495838660342, 0.08386986945156957, 1.0090296163245172, -0.1577981032612112, -0.9069881243174674, -1.7855642149077775, -0.49829699982648995, 1.306268750297413, -0.4911110728686704, -0.7048075160419209, 0.03238850456611322, 0.08737716896528978, -0.4336368554230092, 1.8969400289208833, -1.4969119972048746, 0.23708420331806784, -0.5602693948859079, -0.7053643640346513, -0.7685406417716674, 0.8686404480003691, -1.3728142710426077, 1.1050182994592914, 0.9840187143018835, -0.028051957480897744], [-0.6628627527946886, 0.9922973870427529, 1.0632565303014372, 1.6664030514420511, 1.5934991252871058, 0.7091207444263998, 0.3432565566156707, -0.5633109442277008, 0.2045740355172985, 0.6927380581050998, -1.3064364065844998, 0.712636540691991, 0.00527455600313778, 1.2447290823452561, 1.0657590721010628, -0.07123703998963132, -1.389202114261806, -0.552523092661543, 2.384743998241263, 0.5414893464297955, 1.8992513919897558, 0.28357281885389973, -2.5194814986686893, -1.90068146719333], [-0.03457148102923472, -0.5537967138047977, 0.8726367988518431, -1.5909163619305213, -0.34888364410542794, -0.2888275430456987, 0.7671764032017566, -0.42151203778398355, 1.0595296359685398, 0.9868576328225633, -1.2881443300725093, 1.0256207459904796, 1.8762261249763943, -1.1082255776328624, 0.00981446925472701, 2.2722578651039598, -0.47391416661018226, -1.1366816666058626, 1.3589527541556314, 0.44248338798100934, -0.2013529706844068, -0.17071352177521104, 1.515243335098118, 1.8300403298382848], [-2.0128099549462215, -0.8363502167295646, -0.9862777653557627, -1.3188812651357515, -0.13345351862355964, 0.8247900394381187, -0.6093779621765646, 1.2145268907637685, 0.6339721539490183, -0.5515337592065939, 1.1345670689241598, 1.0192009830712332, -1.0609859657300988, 1.4425827656919692, -0.73903996692958, -0.1857492808912206, 2.420131328606728, 0.8603504655920591, 1.0924312638770723, 0.1275224698520926, 2.3292890732305613, 0.25179843771558413, -0.7798357799621383, -0.6105081214312269], [1.6813816107449857, 0.6736319239946195, -0.9835186955718973, -0.3228943320092081, -0.43303200844200596, -2.338260740280799, -2.368638551653625, -0.429309318465387, 1.3443357097443278, -0.026695922064069764, -0.4569662320133189, 0.2074121238302189, 1.5097615257797254, 0.7770074737170581, -0.5356213950678671, 1.3674932902247618, -0.02611295484861741, 1.1294202854481237, 0.13706940008813015, -1.401375064622052, -0.22370033052701238, -0.11702275142249151, -2.160251061761059, 1.0369591685718293], [0.0029457368543575817, 0.36834652607484486, 0.49244472218893315, -1.6401290621599713, 0.5672560451566688, 0.6638032838407837, 1.113781950718098, -0.6459745866334099, -0.7206062662415628, 1.6462771596536026, 0.8330830602505394, -0.5601734609890254, 0.6847737174765066, -0.17720387562003423, 0.8188756812598129, 1.4309343937894834, -1.2277580310199085, -0.3640584363629013, 0.38319573742426427, 0.32958996959673176, -1.2875398474495912, -0.7515814780316465, -0.034695916849969304, -0.8596916160363587], [1.8086690322990226, 1.405738078795288, -0.5164569948393475, 3.2061512061395545, 1.1862705476996622, -0.053267863266567954, 0.381497903132578, -1.317934065508406, 0.6883643772924477, -1.025555529822409, 0.11579083409666913, -0.2056581522958409, 0.17845907587132656, 2.3155067049065527, 1.7512138993016435, 0.42981270466689003, 0.7116490240428168, -0.3882605985197558, 1.369775041441988, 1.2299168813824415, -0.4194089983478174, -0.11137444053144836, 0.9314793682620054, -0.14783594844274267], [0.2637307519459905, 0.023740686639432736, 0.5425103284980393, 1.0125748727119923, 1.8779564529505022, 0.3759481887891333, -0.3075899824056215, -0.24187032730123306, 1.5058370224923685, -0.9755603833840375, 1.2522307962047965, -0.15783896738812156, 0.01029062919266141, 1.070336648154553, 0.7819160318469657, -1.2517753919246648, -0.1516512591143203, -0.7295364126813896, -0.8421421024223887, -0.127768680923001, 0.24308620929111585, 2.581397523483473, 0.2921958445744375, 0.9949935703304462], [-0.5544818523905718, -1.8194647798115136, -1.1195694570881487, 0.24181588662531808, -0.7934474323161047, 0.8306681521784068, -1.2206038413101783, 0.4692793715564956, -0.7231173013444381, -1.022963171708983, -1.119674907919398, 0.6024408998621644, 1.6946859143037893, 0.4260496970264199, -1.5702613609122644, -0.12183907558468565, -0.2825646119468629, -1.027518411323406, 1.5739540187307581, -0.94646557647084, -0.4465007301303906, 2.0337999489648864, -0.7359498958165924, 0.4279394762373322], [1.2734412095723822, 0.11325692259597898, 1.893537157177025, 0.3053513489875079, -0.6225329074376335, -0.5717551474775779, 1.1721459045907925, 1.2984690553921645, -1.1281447087202157, -0.47166508597814344, -0.816876986861294, -0.6093164921968297, -1.1365738272278276, 0.3314272186920462, 0.5984281989847574, -1.4264131470334764, 0.36522448256728657, 0.23754201373424624, -0.2758617076622511, -0.8014360145304695, -0.9891090696082867, 1.6788805994852432, 1.0047543278613074, -0.9362111396763588], [-1.725676438950941, 1.3544924891652341, -0.577206534540024, -0.3890652739192766, 1.025518796749052, -1.1814279482260615, 0.06390049901574038, -0.3916264883532747, -0.4608902068486602, -0.1993872261936497, -0.6575704498787094, -0.33190636429654663, 0.8921837915034545, 0.3986597017701749, 1.0147517822379812, -1.6210236690234319, 1.087223028628342, -0.8383078453145295, -0.3266273258027325, 0.6444528667821559, -1.0223156741831407, -0.4975456227855755, -0.4373594814005188, 0.4062290382811942], [0.20748601882480944, 0.5408886523663594, 1.9093413067836513, 1.2989900824551448, 0.03668182040062343, 0.2307496808551551, -0.7410133332115021, 1.7597378589684407, 1.9399783038601595, -0.7859651522002338, 0.31455043125936144, 1.8295250388437905, -1.5707285111895677, 0.12770047764749787, 0.4594066045382897, -2.2227942882989873, -0.9233446905289722, -0.19206956439220169, 1.0852210702744038, -0.8135799810197007, -1.1022078474000931, -1.3670503252819353, -0.3761339127259186, 0.7483691644126503], [0.08940455332988965, 0.31398914702040087, 0.4538077555504224, 0.7604411055222132, 0.5741286786878049, 0.12664401669008238, 0.969926985904402, -0.28215948450918393, -0.01672077508519287, 0.12949063072457154, -0.7073505098035422, 1.3317854712325046, 1.0894966521792413, -2.5775092537256508, -0.1489590112949643, -1.902622258930354, -0.47194820298928025, -0.02755706705974212, -0.7876829894287826, 0.406054377180747, -0.7734676201132769, -0.06617005010936626, -0.05858483193479669, 0.20304280584819742], [-1.5747481784027562, 0.4562975149818416, -0.34139618643291, 2.0274161633880277, -0.8804078988411878, -0.20117247226413576, -1.5721397819955836, 1.833988690952878, -0.2895299215508623, 0.01854624562500468, -0.025145335945654258, -0.24756322783187235, 0.19947598561049731, -1.2295924723823366, -0.9894932835979643, -0.15252804088070687, 0.02085707477768236, 2.0169060950065587, -0.45222033926966604, 0.8071784058560643, -0.14968917095282624, 0.5209622612176434, 0.6011250618840771, 0.35568899728621134], [0.4930300824979296, 0.8010154004789257, -0.8644985266782668, 1.1727117162696798, 1.4131570791541956, -1.3985630911167808, 0.5918094045696458, -0.48031923575908375, -1.0355342178680078, -1.2259295810035489, -0.6612193408527359, 0.3665068320329719, -0.46517414947007457, -0.3739160920660032, 0.4242004534512509, 1.2570568029572622, 0.3414113629271215, -0.46852774853495943, 0.679162944982589, 1.1234079856363042, 0.7396132694011748, 0.8187717939932809, 1.3444697127707745, -0.8485074661982532], [0.8287608372264588, -1.203556537599287, 1.2282907309973894, -0.6653073717381089, 1.3498696092314828, -0.22675668427618656, -0.8760066999786154, 0.32520445189419417, -0.5311499582877832, 0.036958290056904854, 0.5220134191190298, -0.019011394170071215, 0.4118929216137451, 0.18361354160575383, -1.4342667189741587, -1.096485974449343, 0.7229445265578701, -0.6362165574186993, 1.3759936803311967, -0.5866499551061026, -2.4803273889583304, -0.5388185943960403, 0.8870780256981063, 0.6448774012021522], [1.4179110127933432, -1.0326969518157147, -1.9640463852431758, -0.4684773725951382, 1.00835830975017, 1.9825771184988394, -0.31107665484958164, 0.8930024761012092, 0.27536237411073206, 0.42243565962213864, -0.4975674217997988, 0.024852563908955173, 1.8495808052591098, 1.3089807245071283, -0.35477660626965457, -1.0976315622546307, -0.6599911520855808, -1.0322098973355927, 1.6090612243607378, 0.07324369187194671, 0.6320889613772759, -0.08476673135686415, -0.8590185749599328, -0.9948525563204627], [-0.008060245392419585, 0.4698950940801418, 0.09570596459766906, 0.33484032222501664, 0.31741482936351445, -0.7329849304329786, 0.423798584727384, -1.93110888456085, -1.0302924293594988, 1.203169876963422, 0.5959233703433693, 0.1873595294682073, -1.7055379820959267, -0.767582877365896, 0.29707576467147406, -0.6885024752110663, 0.8210053429617203, -1.8887363059219389, -0.5621352636055905, 0.25816344179632206, -1.4805953234367484, -0.5852112186673616, 1.4844624109115958, -1.0957539696531147], [-0.9985738956748882, 0.5682795995512321, -0.8760645938658612, -0.9459623718389644, -0.8292396824000999, -0.5223056061030925, -2.17734694028642, 0.4205771968358624, -0.9190591708081397, 1.6940244187643014, -0.07346148451838493, 1.0709892916447132, -0.16801365128150067, 0.2481751830140796, -1.9218588019263394, -0.5585260821698788, -1.4524923934642189, -0.1303744381773771, -0.8183586249342216, 0.7492128650074759, 0.8100046232251296, 0.14659673998999753, 1.1869724148064982, 1.8079834719517203], [0.1179247856674568, 1.0618373315571477, -0.8801192798298518, 1.0686640268847445, 0.03274555502819726, 0.17604052235784953, -0.08253690348932055, 0.6783298384738681, -0.38098799625843677, 1.2384959173902057, -0.8051101814513617, 0.018798149959798005, 0.07520004918840076, -0.5478619750437137, -0.11794757565945865, 2.1223185506471616, 0.3757101243446885, 1.2481316585409439, -1.1390256712624114, -1.4233928278482617, -0.303067158592563, -0.8059024104803243, -0.3644412863096891, 0.10341471464120414], [0.005015518424444522, 0.8875955620016407, 1.4882988766919316, -0.449049727718148, -0.06440339865909342, -0.23591363942026042, 2.3303287104122337, -2.020525845285121, 1.3537975907356852, 0.47991982110714776, 1.98703243052964, 0.6107221756143593, -1.1693968286291898, 2.6206809953394035, -1.07240276697582, 1.4647041878972842, -0.047725352729711214, 0.1748014603311479, 1.1086941725295534, 0.5485026879459021, 1.4469994128045802, -0.7579329135619179, -0.7278281624892751, -0.5301766818326653], [1.5191530330049956, 0.9397657918549579, -1.2855059060239231, 0.8183215442734704, -0.11379366179699282, 0.6064904035840579, -0.30991068561912066, 0.16684942394274524, 0.9764051385208544, 0.36366458220033016, 1.3221964407924371, -0.8776631426232764, -0.678910851346224, -0.8271055973553414, -0.5146134146126142, -1.3119675876676078, -1.7748991252321524, -1.32436170134389, -0.6235039513626275, -1.1180147801922498, -0.36949208477296885, 0.04117648033403418, -0.6757936814217145, 2.648071003639365], [0.08115143956627312, -0.8217474913537097, -0.09600816088385408, -1.3696737310206593, -1.4468824168354935, -1.995456283631328, 0.11625581543502726, -2.152275398900964, 0.9385241663524219, -2.5333906917912974, -0.12680503508843155, -0.3051593662054877, -0.20796936434552676, 1.544622557090103, -0.6307222957712213, -0.5584179047064892, -0.1422146214021396, -0.6895054807084731, 0.26555245294972574, -0.8077911401020711, -0.8458444057880782, 0.4675781010124529, 1.8565041119619703, -0.7391346817777696], [0.7748649671579872, 1.3883070668323434, -0.39529304826279504, 0.6211139026933846, 0.1302135402514028, 0.057463494735399266, 0.407154860225486, -1.5585034284605126, -0.208291170359501, 0.3027276527144703, 0.8649333650798903, -0.5477545886084959, 0.8458137632906222, -1.2353551559926403, 1.8295627111145167, -0.6779958806686454, -1.3674159064921025, 0.41302492531577223, -0.3372750455471717, 0.8004299150475193, 1.0705639055674285, 0.5071930008417336, 0.4988583476572498, -0.5631417229495522], [-0.01285515492832539, 0.16646214484746927, 1.1361262238678882, 0.4866439474462498, 0.17508294271999836, 0.04036790368323004, -0.761270022366981, 0.05210698398987611, -0.2865095077938837, -0.9114976060618734, 0.8751276785351375, 0.31578946775814964, 1.0969535365297904, -1.360524987463361, 0.17663207754891258, 0.46969094571300185, -0.7487914557741235, -0.4604084054956235, 0.6887803640199277, 2.556578856512042, -1.3052991722570477, -0.9565421411798073, -1.264338640709978, 1.0216173100873251], [0.5238302274695745, -1.220133280971544, -0.837486395306658, 1.008723590701624, 0.7239993122137195, -1.2580426921200676, -0.12206604125399972, 1.0046601430204292, 1.1235725341974776, -0.40571459034297325, 0.34235535892196645, -0.4649072650583482, 1.1624029460158474, 0.5509653334634308, 0.4584303586756836, -0.34027824459992745, 0.9461182292953333, 0.08114537411504355, 1.5322881093756344, -0.9104162053633966, -0.5210003757259692, 0.006495729150062686, 0.18975682377078024, 0.3851806582389658], [-0.9158254789744189, -1.3310470622331119, 0.20441274120400585, -0.7866365100181968, -1.567782606164149, -0.9664948110924821, -0.0793026336390083, -0.26531625887654703, 1.0917289192582738, -0.8907333889134098, 0.5309668377435939, 0.7343176232233135, -0.6418678678856703, -0.09648002448411998, -0.33287178067602574, -1.0287826045320998, 0.145888463606632, -1.5739444555932058, -0.7241564079536251, 0.4886181656321409, 1.1056357164922452, 0.12479225659503368, 0.25943463665955974, -0.840272880077016], [-1.0953532522245215, 0.04849299902545918, -0.5130624864918344, 0.741113487751353, 0.04636955459068841, -1.8233587395663227, 0.8631629503850785, -0.38098908546790994, 0.37414298889154984, 1.8275884722744369, -0.8547729440644665, -0.9965557591926654, -1.2059141199410754, -0.9434749432493281, 1.0603417117535627, -0.06505056796610381, -0.5717405574764939, 0.752682455958329, 0.9447525715064704, -1.3040144677833416, 0.18864605089001962, -1.9868040467168635, -1.618674242793912, 0.11228905831452148], [-1.226038373418069, 0.18381018450089193, 0.08584573185303956, -1.079522879018715, 0.6710558309242097, -0.5999187744521134, -0.8355807677085904, -0.08657557503416614, 1.3000149439481146, 0.5972876426808242, 1.4546272566051381, -0.37950489351746336, 0.15735388748855517, 0.20358559525425088, 2.4743040356024446, -0.31323383871938637, 0.6313662178221776, 1.2842358291341722, 0.9283153553678091, 1.1384891822774712, 0.6040344937609752, 1.0936840157536323, 1.8786896221934901, -0.14484487435052784], [1.2116715384118695, 0.013833108811320757, 0.5491632626435319, -1.4885706899673579, 0.49888074248565767, -0.6725371433870443, 0.24391153667133272, -0.6624871271588617, -2.087370672077314, 0.8038203575161452, -0.5507096561307869, 1.355268244970302, 1.0601407406052805, 2.2722925098084157, -0.792917243292399, -0.9463218846734588, 0.5719281206599444, 0.4577372639004019, -0.07756476695581989, 0.07151475395521789, 0.579876425102159, -2.815953791432985, -0.5515619559153568, -0.030965141569994997], [-0.21437022742209677, 0.9373864165543366, -0.6078603300333194, 0.36577518842567086, 0.5118013283383984, -1.7540337296007666, -0.614706644957594, 1.19236849297015, 0.5100307065571685, 0.7045375940543283, 0.2574955914085809, 0.09251976433573154, -0.2792570891102316, 1.1648531258687296, -0.05195374737321386, -0.33705055051858074, -0.2578837050005419, -0.16814427879041116, 1.816861279913298, -1.6097182740005658, 0.13292551520600968, 0.29330517926291927, -0.7882450042770024, 0.935237146045169], [0.04190314304139169, 1.7700653126849775, -0.6633697190755864, 0.3687015459225299, -0.06710530494896777, 2.313940594549129, -0.42122154760668024, -1.1229155281700987, 0.6003148536392416, 0.733921615817506, 0.2616220385707904, 0.26949782931847716, 1.5216850863071487, 1.4920764564260787, 2.180703531592118, 0.13406556580075515, -0.9373414302089939, 0.6887592112434373, -0.5372179887715346, -0.6462578885525762, 0.2536816316136703, 0.4413080538257964, 1.258105451994664, -0.18891210696878755], [1.442914455159683, -0.5247276478224944, -0.6504734769749516, -0.17518669111354215, -1.3047522188581235, -0.0458032674370507, 0.8477598677856116, -1.1620139583520845, -0.6017887310198643, 0.27620602888373846, -0.8835926238979352, 0.42025989792300966, -0.6916499200724087, 0.45341067914527317, -1.8744182012813886, 2.436801158845642, -0.4902648987564278, 0.019486016892559396, 0.7800729750446147, 0.609463219063515, -1.260250607670061, 0.1374245483021477, -0.741969085603786, 0.5238215522772834], [-0.5400051291739976, 0.1975026478013648, -0.5019412254630902, 0.6275237588784656, -1.2106668281616644, -1.8502531118388639, -1.3113804556241784, -0.05945499447688749, -0.2075142204739504, -0.046467282057880546, 0.16063583679853924, -0.41277452213859356, -0.03677843456191718, 0.8297629254229952, -2.0906742130506157, -0.11053558428994542, 0.726877770994891, 0.5040376617866337, 1.14346663338418, -1.313710347290477, 0.4794152677342986, -1.46512809367695, 0.7842794167502515, -0.7396269405120067], [1.6190296787142535, -1.8481085395099541, -1.322038403508056, 0.4579613779857227, -1.183980837554713, 0.40083818578095326, -0.5716699710371624, -0.7015062762435165, 0.8642619054141294, -0.861078112085205, 0.1482831342853891, -0.027528181926008147, -1.0483941500420828, -0.4759951506740176, 0.41749258005931383, -1.7782128279408804, 1.0295142912148914, 0.6384971232766309, 0.3285973621327174, -1.1728560902919856, 0.12165604991497478, -0.13254743805117342, 0.2982801429850395, -0.6806411892699207], [-0.4847602772001797, -0.28256868062867196, 1.8332981241704216, 0.024497866746139903, 0.08158534524039047, -0.5293692654368924, -0.7270452905433018, -0.17201455058594842, -0.5402942642169103, -1.2955170069214037, 1.965797249470521, 1.4777079988290762, 0.8165496885108936, 0.6656864719804384, 0.8051260658632486, -0.14032058880012735, 2.1541609475317913, 0.13197054218174004, 2.6557188882064082, 1.211357381507192, 0.7282631398830296, -1.3240510226932063, 0.5747325119156398, -1.0850238560089103], [-0.09158434550080821, -1.5569852142575165, -0.39883068391122967, -0.155152629168517, -0.4277141336285957, -1.0440272405361681, 0.4295165756433052, 0.9290642878208261, 0.9102012424889769, -0.11948171457400568, -1.405554250480849, 3.039539361545248, -0.7951615142411874, -0.511818006983602, -0.38027434147157957, 0.9030886667850053, 0.054228448458505996, 1.0420143233537433, 0.6434489247033882, -0.8697836650439471, -1.2448128506448861, 0.23829409021852088, -0.41932373964247377, -0.9650331623413264], [0.1300852990727088, -1.4470611028198639, 0.3790720662528618, 2.6489227212036006, -1.198558639274052, -0.026111622460021015, 0.7797562170703664, -2.4577958496908088, -0.8347989420760162, 0.4520285841181495, 0.33555786496619744, -0.8655191175932038, -2.1447622927884753, -2.25600938502376, -0.3724019956901188, 0.6849595608969163, -0.567944149248732, 0.41320237180749814, 2.296000982784875, 1.6949244856200827, -1.3367949074995187, -0.24351027140313874, -0.01145575845928205, -0.0628071398081105], [0.7415901773044983, 0.007355438062589812, -1.3276790479181302, 0.308896192836715, 1.5779706736806758, -0.17925691664445084, 0.08592453303774751, 0.8884972841405282, 1.2545406940608665, 1.9113208327506268, -0.6711896078351524, -0.6618895467978926, -1.1176871525375531, 0.6459086381127068, -0.9944289560935353, -0.5497095160621787, 0.9138386865933908, 0.04536658991533736, -0.32011464536823325, 0.7942072558044558, 1.256678010695784, 1.0931079302819546, -0.16273343059620055, -0.2672467815419605], [0.9545626634649464, -0.9689335070128354, 0.2968807958801357, 1.174880380739875, 0.5593276135167228, 0.5114038713888399, 0.31372090929780905, 1.3438799194756028, 0.3219682498361358, 0.45580795764574994, 1.4207434777486045, -0.5921962415356277, -2.6171637583674188, -0.32454363912995915, -0.14307047127224012, -0.31906435780288855, -1.3638680024163736, -0.734073464715458, -0.040027964854430914, -0.3563619230554542, 1.2975988314995075, -0.37041847529684885, -0.411513428092309, -1.1487250054857272], [-0.14714363389739304, -0.015280531861283258, 1.1138085341729314, 0.5386890408083669, -1.6167029767441972, -1.8512869622943176, -0.3101501643263692, 0.9381798019095932, 0.5693239602968216, 1.60610898565075, 1.9480701944326813, -0.6911026498277996, -0.16938609780070152, -0.9750964162939564, 0.19078119957784892, 0.30761396844797434, 0.9920081108985003, 1.4018938578401556, 0.8955633358838797, -0.9900929631971187, 0.5805083514207803, -0.31626436984136974, 0.18034834274630088, 0.8184634072148762], [-1.7472634540204746, 1.305011227933953, 0.3576621662465511, 0.3272563794302427, 0.2112003291345883, -1.4605818374989488, 0.15683904465758963, 0.20235178064043394, 0.6301784193123071, 0.1198724625705959, -0.2929914610914753, 1.7423075160311776, 0.20095588438135986, 1.1107555215679537, -0.3205491193516296, 1.051157782825825, -0.39955543577476854, -0.45532428821355925, -2.053544956786544, -0.8795397871270337, 0.9998139713570199, 1.333929425382584, -0.07562913727945973, -0.0673597933503217], [0.5738452158106306, -0.7742991206126, -0.271667511377269, -0.4312227670020153, -0.04266108330190492, 1.5870544995234417, 0.8814988958919616, -0.23998559636379296, 0.0064560045744660064, 1.5119573027334696, 0.29530826218511186, -0.3083168696090112, -0.9786703980092338, 0.722244342610255, -0.9298112052779075, 0.21286615133675593, 1.0950154982459572, -0.9645714774167191, -1.3992370768575408, 0.3929163597765482, -0.5601413935194317, 2.9592521675461336, 1.311678892963876, -0.5046892527539527], [-1.0678661491553314, 1.6206133223486618, 0.834108802537147, 1.4455463253859655, -0.29728688901936906, -0.48901644070981215, -0.4246785192508356, -0.8821273697837309, -0.7237928269616561, 0.29850528346729427, -0.13640591079604517, -2.964257080382516, 1.5213460681578095, -0.3968961870355748, 0.8353581462521045, 0.8499793733111833, 0.588871702316908, 0.29445399339181677, 0.046369852658637585, 0.009226111203436214, 0.22027899070955095, 0.12091881744605715, -0.08140679446774816, 1.5280105205330703], [-2.2041424445506697, 0.7856468726414599, 0.7618701577833679, 0.06567285007274799, 1.354797079759306, 0.028600850126912786, 1.883902947713528, 1.3746917687546212, -0.3359089296436706, 1.6422996501860851, 0.017745540580550865, -1.6271421162285826, -1.0640979454314325, -0.5712502673846728, 0.16749554462060445, -1.6174177416928406, 0.1981731754158772, 1.9247250996072744, -0.8052146849797783, 0.41552249909249717, 0.6696966139954367, 2.739603713293487, -1.6227335818511401, 0.09574928792969796], [-0.7709480117220463, -1.4025944501113299, 1.8620302642435007, -0.956022901464931, -0.2460335385024824, 0.21639024027884504, -1.1180322754688716, -1.3790477299751447, -1.0379806302353862, -0.1543012041842451, 1.2974951293063253, 1.0339969973302334, -0.2767792110682351, -0.7650839965241282, -0.04114794221130138, 1.305940400015886, -1.0084698204362668, 0.652335477156003, -0.6969307787073862, -0.059037091443114184, -0.23922107520544228, -0.008004763783585812, -1.2408259786896398, -1.0754073214626243], [-1.0935366560443087, -0.012093673451591866, 1.1208803891122654, 1.0844897738604036, -0.3433214301317305, 0.04557399195578878, 0.20536586367612475, 0.8749551820259426, -0.7652814015209034, 2.028070745816324, -0.349072243374913, -0.790895120020117, -0.82869227570684, -0.3664438449550992, -0.5686883048096465, -1.4576036079514485, 1.2533451364308659, -0.43710450686457986, -1.1764449278157485, -0.46475110543571607, -0.09922044966503227, 0.507507080286252, 0.9818691290494413, 0.3586005648925226], [-0.5898385068538438, 0.0009811028509578601, 1.7676481345704864, 0.5224833344950671, -0.1508493981075654, -1.012922831319829, -0.46262477226390725, -0.7545715673571934, -0.5891819937703047, 0.641780932631104, 0.5272583876898792, -0.5939549847340022, -0.03332590953184574, 0.7533727864039166, 1.7262617979447759, 0.19931435854243512, 1.359093646689411, 0.41747276662821137, 0.6028369424047954, -0.7403510804715099, -0.8664262416700699, -0.45383567182884055, 1.1057981717158207, 0.7673957998230011], [0.5793280345682524, -0.15544195959336343, 1.4552966724214034, -1.6232219576379425, 0.5763411696130714, 0.010115193210406043, -1.6795007881176856, -0.7802817943501171, 1.230302929866893, 0.6688816374302666, -2.4029600863081373, 1.7972349184053669, 0.5901512338931051, -1.0685625688775247, -0.567539614990698, 0.3577753033879362, 0.18166474649771322, 0.2722816162573604, 2.062852805780256, -0.4568074891610653, 0.2275503286165933, 0.5266120160097465, -0.5160532384348048, -0.03596913713146678], [2.3744739735977434, 0.10637324363839351, 1.0566286266040306, 1.1664192884830173, 0.4259934396721921, 0.5537784720103345, 0.6557581536648142, -0.6547865656904339, -0.46394407712698316, 0.703759214583293, -1.894675594589674, 0.8709922446133169, -1.2180779134538622, -1.9836161535603816, -0.48889967713474897, -0.41634064721223896, 1.5432453949207119, 0.662382217908814, -0.5400097110570237, -0.411793653097828, 1.2716214221063558, 0.42826098169830606, -1.6171852400300324, 0.3581571423337211], [-0.8719750731958489, 0.4061514008610102, -2.094428962202183, 1.5290159176348013, -1.4509579159629604, 0.810896149267354, -0.9710342911046993, 1.8567864850775748, -2.0291184029606555, 1.8191792726310239, -0.0010613595802882781, 0.08719128948115858, -2.3228906347317286, -0.9373441016116844, 0.11670644706868454, 0.7986374341803397, -0.8393664255329146, -0.674063385881735, 0.8332264883765749, 0.4149264863386431, 1.4561124715102443, -0.10094904138573096, -0.8383689291532075, 0.2749402661281826], [-0.7258257404252929, -0.47473884928463994, 0.36673818751936876, -0.7405293200990818, -0.25585655634008386, 1.4448817988965699, -0.7079090583163499, 0.22333707693828522, 0.842695225582725, 0.5237527922466749, -1.3738737773757703, 0.2558760140114376, -0.8002167854695088, -0.20741472208912937, 1.1383178137384138, -1.4203731258387324, 0.398852348089019, 0.9218249113556226, -1.7426558340402365, -1.148602750885575, 0.41891673756277853, 1.004900940150422, -0.6236464088825854, 1.0763847748426112], [-2.1944862539919754, -0.288289315527936, 0.9729264583987631, -1.1100681855250762, 1.1963530639780948, -0.10092632936779586, 0.38458967599225724, 0.945981076811814, -0.7868800645731643, 0.08010703794676045, 1.8339858809394223, -0.5863639433880729, -0.09579456957708726, -1.4768939410178517, -1.8503933231391445, 0.15005548226355414, -1.1421230078267097, -1.1058801028671787, -0.41061888688047105, 0.24825815522420897, -1.3601718038757917, -0.7827742015341194, 0.26022043491728153, -0.6768442147099681], [0.898797362525846, -0.07597267066367835, 1.6111372083561277, -1.431687367741448, 0.8849823740264587, 0.024243801850198827, -0.7377949287461527, -1.8059119913066743, -0.13814030061846996, 0.26701437698883884, -0.2504671726404353, 0.7535740619131982, -0.1766616544115799, -0.09427809935103743, 0.12196436045060326, 0.865857278582979, 0.19849328620212495, 0.22937363418529727, -0.9855866714571248, 2.277289013550739, -0.8617107392627136, 0.8430990589118954, 0.4306398763408286, 0.48567220500455466], [0.7007145408030588, 1.3377228362903484, -0.011737913925297005, 0.8708488304292457, 1.23653506373953, 0.035604846513302, -1.235917274394918, 1.0630595254126791, -0.2468394781668566, -1.2969477847913462, 0.1698705482147493, -0.10519350746444471, 1.4515539139293159, -1.635615168609621, 0.25953585446954236, 0.1609198161923714, -1.5298583427768186, -0.23232366353300624, -0.6274970178516851, 0.6261136727080466, 0.7199604355478898, -0.5757587989141199, 1.4430002470510714, 1.7798657611229192], [1.9636619714950851, -0.6542109457477125, -0.5384956678553272, -0.5936471274130658, 1.160042928560241, -1.7605267197537173, 0.9080908255130348, 0.12186743018602234, -0.8218784569628085, 0.18070226874564488, -1.8627777652689073, -1.1215772104770039, -0.47181619261692676, -0.7542116384188954, -0.26672720975703795, 0.76794000086111, -1.4323207611670323, 0.8979064995739745, 0.10462373320476925, -1.1412510505189377, 1.4336169829836465, 0.4192727871971494, 2.0710754946713408, -0.62171952167025], [-1.2037064428536852, -1.0857916619236636, 1.1453771031534252, -0.1744759225712461, 1.0330537915179292, 0.7808989000614392, 0.7864317181374652, 0.5237281964498219, -0.9433349712405958, 1.540923394097314, 2.4850532395066516, -0.12522844069493652, -0.6837770664652381, 1.0849508943115234, -0.057181349127638156, 0.3115389933893643, 0.7710049365736797, -0.4375272950650584, -0.1795841766565654, -2.851387231843716, 0.17258927401600357, -2.185426645277443, 0.37520298504174915, 0.9583317087140942], [0.6579554743604281, -0.2760621564921538, -0.6279717165300158, -1.3918730135310398, 0.3913036888253639, -0.24673287251696133, -0.7026118582632163, 0.6119448332184382, -1.0723263143468291, -0.8917482308346785, 2.014034131967146, 0.08734977772111897, 0.7342043959400237, 0.44557639886484746, 0.1481213355908898, -1.5942601204505877, -0.7658380854477119, 0.4748788486145107, -0.13164779742265129, 0.3490923894381462, 0.8039458696017091, -3.209038184625199, -0.23275216341966373, -0.1618278258909421], [-0.2930052279249661, 0.8501556684253734, -0.1744243327844467, -0.9872645918030286, 1.4630363802819721, -1.1925162054245806, -0.30155136779219904, -0.2382031198918221, -1.17005486711127, -2.183377722497246, -0.6072164319132347, 0.5350518393285134, -2.1655242349778656, 0.3824682999559008, 2.160462795002358, 1.2137078791679117, -0.9175232412836469, -0.07298536429762383, -1.0966866581081618, 0.6790287471539103, -0.3990952567720202, -0.3416515728391993, 0.23782931177909494, 1.6880666437082854], [-1.3140031701446644, 1.6887363866939755, -1.299241840347895, 1.382204246282348, 1.3159296541290044, 0.09577076629706385, -1.7317485426520722, -0.13585215845756377, 0.9918125991162979, 0.5937041822292053, 1.2128859552496687, -0.5326736560360702, 0.10703142154770434, 1.6569823556074372, -0.20433758909529634, 0.40076668422184336, 0.5421170546212264, 2.402857814810524, -0.5631836089398385, -0.005227820888525795, -0.9122545177044035, -0.7050846038415363, 1.9862769576923018, -0.20924230809442887], [0.24131839646566178, 0.564320103102024, 1.2273631854489688, -0.586537692991387, -1.9180921989177169, 0.1113395229368309, -1.87284423814097, -0.8025873437042937, 0.8960170160236809, -0.26610699705483576, 1.3860744845899284, 0.6434365091603741, 1.9119585405710684, 0.07043058585374341, 1.2321047015421085, 0.2071199316909013, 1.2287121155561904, -1.0886792630417368, -0.8577033348536207, -0.7423257612652061, -1.4706518244576794, -0.723006970394434, -1.10577982588423, 2.4103178846558335], [0.11310866000100962, 0.6426164468928042, 1.8214905416974057, -2.670650453504848, -0.34964914736767855, -0.12733918479190043, -1.0897505894667618, 1.0792704381836113, -0.7152441757515711, 1.3959896999694759, 1.527871303883668, -0.30322138980952873, -1.7372723801091727, 1.0232102614444474, 0.3532622684061493, 0.0025370803051118686, -0.44003147949054644, 1.8258901158012089, -0.4835973600426407, -0.21488150929042724, 0.4166300153784534, -0.9898840531745245, 0.34400994846875005, 0.8577609474803014], [-0.1722964493186573, 1.6000253931455808, 1.6678873580341056, -0.06171361557458917, -1.1864554436030919, -0.23480474624851075, -0.18747069708298472, 0.7363975130670206, 1.1503610185944275, 1.2375569865712226, -2.2246740317094527, 0.2685468825667609, -0.6208973966052862, 1.740982628608189, 0.39974475514219815, 0.552018924376937, 0.2630446725640871, 0.8410631558388992, 0.09830544930495047, -0.5787148627224784, -1.2740897688768673, 0.2446974458403455, 0.8777143803841672, 0.025740209281286678], [2.026691175991658, -0.39846140841262756, -1.2025284132816527, -0.2509913141813056, -0.6121122614932155, -0.04531875932711754, -0.6252168011604111, 0.24388495208331065, -1.2477560640578893, -0.5016646444186683, -1.0027970046165888, 0.9218046562061997, 0.8561729091964101, 1.2369265240423943, -0.270915074251919, -0.18009280362482374, 0.6501462517910587, 0.76565250848498, -1.3614720461665897, -0.10220010971418007, 0.3458849293258041, -1.3980606295904627, -0.4515926347772119, 1.2858308163824328], [-0.6120885644432856, -0.8385287740323331, -1.1824567356600466, -0.1055339678791685, -1.8226121785106217, -2.2119334985226136, -0.997470355331924, -1.5249065865259026, -1.097668095821741, 0.05873080078854463, 0.05669068569724806, -0.2537651675122218, -0.29978416252996515, 1.7346198299434585, 0.9025731817733914, 0.8563136314306422, -0.7456779612922664, -0.33094045241662506, 1.1210517324610108, -0.4641724109990929, 0.9548912595020141, 0.6554256407148128, -0.8535581508435225, 0.6149813842433348], [0.13841598384435325, 1.2916361367060991, -1.4380772027897581, -0.8855686383130155, -0.9236932467246208, 0.571441113337666, 0.4969988663278868, -0.676292407624122, -0.6173479574814572, 0.2855136051062768, -1.1890763667647966, 0.03764450375543062, 0.6416412683376521, -1.0646267526433593, 0.3648159679438052, 0.005012624729707132, 0.3002148916273623, 0.9229376435490421, 0.05642055035097903, -0.1990097659870619, -0.7941405206653298, -0.8846385295189314, 0.027090100244477493, 0.12141368112308702], [0.5615148169140382, 0.33448154512762357, 0.372196272213002, -1.0238992956935093, 0.0685252034969341, 0.7871002525524107, 1.1621428568876673, 0.5610726375483652, -0.6000633164367232, -1.3897344947726478, -0.17216730895341356, -0.05429707532540958, -0.273869679584822, 1.0041245949886661, -1.6781239037145892, 0.9271794135285052, 0.12210574352067106, 0.15875472442940178, 0.5636730227556705, -0.2906175100510633, 2.0483970384861294, 1.0389872961108957, 0.5710435359658631, 0.06143772242729911], [0.2960399071321276, 1.4600486904373755, -0.9148117053516253, 1.0125953391206612, 1.2035802102805653, 1.1824570413764368, -0.4356215740397364, 0.10028019185289544, -0.6329147863904924, -1.4187273626487382, -0.6035768323002212, 1.3007501694465131, -1.6508522933554193, 2.7726440223927105, -0.27303262252041255, 0.14471955883083432, -1.3749347081175747, 0.8587037382000564, -0.5880962830684899, -0.18758078076389195, 1.3321154008220093, -0.19592832239872698, -0.811685659492356, -0.29157100095057387], [-0.5686183823255978, -0.8851482420434905, -0.23876624192017123, -0.44447086413193604, -0.47373300412510255, -0.4666650973982285, 0.24350851234777698, -2.2684099102790363, 0.7427762246629092, 1.0688782743067815, 0.473826928787317, 1.0986489196447684, -0.8883312895169221, 0.7800256694202767, -0.03689939200403093, 0.9066804908403745, -1.3260791293794056, -0.04365117115150968, -1.3131102311373406, 0.5064501910611553, 0.06281841364714504, 0.6614539753775145, 1.3084986696185126, -0.7677286884916129], [1.4188030558787157, -0.0654020090345385, 0.08193334189162786, 1.3266792349539571, 0.671161696482736, -0.13884019962339558, -0.3789557496811389, 0.6961600506945838, -0.07724393621827313, 0.8246480087450019, -0.2420077024666611, -0.43406343876200726, 1.6087857057101573, 1.0887923411766212, -0.4684644791748951, 0.5439025922567786, 0.5070697803069222, 2.1633611873782503, -0.5953816783054294, -0.7029972244040176, -0.6086154247671212, -2.6359271547139356, 0.47613161958339745, -1.8535215247096546], [-1.6870931826072773, 0.3469277646971497, -0.3508768663995136, -0.007472750862019059, -0.7276439555906278, 0.945102724845005, -0.20677335409703718, -0.37518159151162433, 0.6074073229532495, 2.2950512994988266, -0.5317213570350284, 1.2023623848733278, 0.3580843146009834, 1.6224846639788666, -1.0129721611340534, -0.9305049518348368, -1.3921651168642781, -1.6310701661806433, -0.13484718203581836, -0.5342219009986813, -1.2052913246913461, 0.1981184301188666, -0.9757636981247932, 0.006047009867229864], [0.703562499179542, -0.9221693133724156, 0.8115143156363205, 2.3904502123075515, -0.35705967107922926, -0.834622172440537, -1.0009792201923478, 0.1512918409786207, 1.2876796980387915, -0.10563523218039031, 1.4055740882141554, 0.24924626459104285, -0.5642051752523897, 0.73777122312276, 1.8701056966997247, 2.4586400036530844, -0.36453945179509445, 0.22244837823568486, -0.16790795166484512, -1.272038008198678, -0.22270011779289164, 0.46248262955191055, 0.0640590117750405, -0.2570345611065356], [-0.21783841355939865, 1.6242293203036904, 0.5862906504327651, 1.1287705071433352, -0.01804287378305206, -0.3440909258747308, 0.729308290654306, -0.37192914519755815, -0.8482009449813268, 0.63633971111503, 0.983657535292882, 1.443984462730641, -1.412554009178853, 1.113578176104744, 0.2187728639433146, -0.9059005413867247, -0.4972811534263485, 0.4591396288457698, -0.8846262412898777, -0.9154608214914787, -1.5055644979092384, 0.23350514887132207, 0.08964012157954046, -0.5655501071190417], [1.5374760747586613, 0.0964686718818828, 0.16204717094372503, 0.5413382098669343, -0.05575722620756732, -0.2983966873372092, -0.6630241960462526, 0.009692193917382937, 0.5395659200387195, 0.7168737467679047, 0.7178362433473962, 0.17196894841394925, 0.7299848876289615, -0.5544623932037032, 0.7372404944790413, 0.036307245783685174, -2.1694090702660045, -0.10922173915532794, 0.10542371881076586, -0.3793691734995854, -0.04975961994513282, -0.5074910829027387, -0.29087566025124173, 1.8567217281181898], [0.2711899669735157, 0.11242122164679134, 0.5882370255376479, -0.09496554569205136, 0.9966994363433275, -0.7545566303719224, 0.39890978920616393, -2.0702213147645203, -0.5514752489628864, -2.59093782020991, 0.9902707978875182, 0.0014502153860132835, -0.132080580045441, 0.7618029475946713, 0.732907883151307, -0.24075000216996204, 1.6653357076169875, -1.5020072557587136, 0.30513104155401427, 1.2531763981770407, -0.2737329898803176, -0.7906684101036298, -1.2009927665422993, -0.26957831104930485], [0.4410103435059952, 0.5894184535016326, 0.8375370831536247, -0.26949766496744937, -1.4876346127228226, 1.0501879870697635, -0.008310642268300696, -0.13710687847283848, -0.7782222129500048, 1.4877475567829357, 0.7128474607666495, 0.3560924610245138, 0.41705746584465375, 0.47081629464442526, -1.4759735173819277, 0.019391425224191704, 1.5156195454972523, 0.7725395190957164, 1.8967749521818695, 1.1233182444732888, -1.0474347035411096, -0.7217140473431711, -0.5984279591870818, 0.4828003429635412], [0.5136226472503643, 2.9917592378505597, -0.3125696150470813, -0.8811790253295791, 0.2240378805857074, 0.14629569409790455, 1.631394570274986, 0.593060500920521, -0.7172616802680314, 0.6994104471446425, -1.4778288356764895, -0.5211198445499055, -1.0052669327053507, 1.3673477788123847, 1.730637530529091, -0.6235042064820182, -0.2953463873479673, 0.860131223806992, -1.0120329789887161, 1.1783938509685374, -0.4922643698140179, 0.48549637985159316, 1.1647539497667836, 0.3318325532513151], [-0.3681306764130205, -1.1074748231710547, -0.011497248837133708, -0.13643571781060954, 2.5217407152041607, -1.2813191664247934, -0.2421158206555167, -0.023418790645929485, -0.3743265361691067, 1.1961489876907787, 0.22599768313231616, 0.18980338208495562, 0.3706682405327511, -0.9908564947817698, -0.18725905621620687, -0.948145523669323, -0.3675577433496053, -0.0817664624298862, -0.9830926793673377, 0.7297173332298598, 0.4751805697507643, 0.5660263881911884, -0.19303439423289756, -1.3429945713142986], [2.1983823033247165, 0.13583358402365361, -1.1065388301877086, -0.809743893078883, -0.5531546399155112, 0.13772214220196355, 0.03488621771791204, 1.2702283964613117, 1.7245920925820766, 0.11663273844680046, -0.26813507244178225, -0.5207219904963125, 1.9153568338668436, -0.6661143701344215, 0.863786201482153, -0.5726190514558928, 0.21096967390309151, 0.4463223159181015, 1.130132678628632, -0.35985797998989116, -2.228677680017606, -0.021997501997123428, -2.0076797075858464, 0.6333858910939937], [-0.23178759066050977, -1.085017453603225, 1.544783615084276, 1.600577641122275, 0.34657396708958277, 0.39745768331825926, -0.678520758320658, 1.5057484775867096, 0.08873862983123364, 0.5289079509576557, -0.7907604461189961, 0.25335188982025236, 1.5157684304435026, 1.2649447226556478, 1.07555685453622, 0.337992549714281, 1.356984868556582, -1.0281832164938436, 0.5655654189336204, 2.152581129356709, -1.3053637995229235, -0.2737061161280401, 0.4178231218633058, -0.8278459629645001], [-0.5368525919129012, -0.4834842392941108, -0.8631393498276574, 1.6412805315301455, 2.0604962261514106, -1.370975622948767, -0.5348404417168594, -0.2231197440802995, -0.5819884287393884, -0.4173224303391318, 1.923601295211104, -0.03676625793544899, -3.0287293570143166, 0.6921086990248186, 0.44735649381479453, -0.13849692505542682, -1.3187209903000736, 0.46225433189879417, 0.24338629674001253, 0.8763413325400009, 0.6953709465392087, 0.8293167058928841, -0.48833873603478983, 0.6758179122109053], [-1.441401345497379, 0.3381040966238217, 0.6382716378598869, -0.4917980426718572, 0.20905075662027697, -1.3204920531069428, 1.3212047144285777, 0.01982608748802381, -0.5590670761957502, -0.3222850303402753, -0.9773409419104714, 0.6233169608822781, -1.1578955692269315, -1.473811087645951, 0.8712949028632212, -0.38535784184642796, 0.6035998839595877, -0.030296255412283903, 1.8856216838519373, 1.2659438601421544, -1.6963185857179661, -0.21606578790511918, -0.4221333012243908, -0.2421299022534699], [1.7257631399107156, 0.23497621258093515, -0.8415723750269825, 0.019147519213026692, 0.5866688277744845, 0.519581567611334, -0.018746085379397554, 0.5485289909836663, 0.4151225587323274, 1.0691654671705642, 2.312067325966963, 2.86126208061045, 0.33894174113562703, -0.3693750374792651, 0.7889179945572592, 0.2797355502632169, -0.6158744868903597, -0.7003136221139755, 1.8457473126821564, -1.9732639463050254, -1.0286811341099558, -0.9725107823633395, 0.0046607157060097725, 0.42978680834916033], [-1.0724675349654416, 1.3462425651233076, 0.253065194769816, -1.3580392909672183, -1.3368290224498514, -0.12327700096211412, -0.2918107725752071, 0.42976355712560455, 0.0609705951603507, 0.23768180309719156, -1.0318255302673318, -1.207402081966431, -0.09407672025548448, -1.1084363686062093, -1.3762321195828349, -0.27769959569475716, -1.3386548565818372, 0.1121653455436725, -0.4698100828924327, -2.197120595643369, -1.7892556548846632, 0.05205996259089557, -2.251461710513288, 0.2343997273011921], [1.6269649067040068, -0.8044176869067804, -1.4075049530652761, -0.7359310509129027, -0.19582258956729542, 1.0418101311236534, 0.10184429114654457, -0.2370433286995519, -0.07902662126492697, 2.2597799198077406, 0.7870182989076888, 0.8714782049843243, -1.0065954447864316, 1.575607529263107, -0.37173630590030887, -2.019799734922978, 0.7481518579637412, -0.10641077399077392, -0.6877250462255444, 0.5419778976083104, -0.8755580730580312, -1.179290541292598, -0.6822238203378675, 0.33038425607589994], [-0.20534029947071153, 0.9682555004622647, 0.14362519733301804, 1.0709645264756393, 1.0719136557360633, 1.5305262850939556, -0.7290637621314795, 1.370594256650636, -0.8890648967036608, 1.0675173571842318, 0.08989710624812189, 0.5152380270471495, 0.08307437203348694, -0.07090951695646054, 1.981305811667126, -1.0779951226842224, 0.027847764304822237, 0.015392458190434128, -0.7146838959339396, -1.6505504232177979, -1.8206275058261994, 1.0594903995931562, -0.8922762713405502, 0.05719196575202973], [-0.11904610491255208, -0.353177037441345, 0.5335079547362922, 1.5096803878278666, -0.31253596869187217, -0.6712019453621751, -1.0932578426836155, 0.7602821799006131, -0.9840230869828398, 1.2523189458364963, 0.3058600030571625, -1.3801686644905353, -0.882191287918253, 1.0732823453022897, -1.3711381043740192, -1.3385529134747747, -0.09307324655176785, 1.633271429495277, 0.11419813470854241, 0.33866911716620635, -0.3423804663576677, 0.5195183728410335, 0.7302944547777079, -0.284718072008509], [0.16262623081914906, -0.20579569098824516, -0.7566255881925034, -1.206018767517873, -0.34493807679951616, 0.6863812756259471, 0.24939777540724312, -0.9950752937328978, -0.1006178471733338, 0.9660912515852036, -0.7079721928783445, -2.4088491732614323, -0.3720583551611326, 0.7160032337433844, -0.6834691334516492, 0.31188191358363965, 1.2074585886510993, 0.5890146086047963, -0.0974767668026781, -1.1890589432964167, -0.9359080209084706, -0.12904801910137528, 0.15448704173881164, -0.5728754108176776], [1.1879638372399215, 1.234145687365455, -2.1818672550245566, -0.8171750943968862, -0.2654540556328659, -0.1809632251664003, -0.4314411500402283, 1.4914592279940413, -0.24276903628413388, -0.30965622276282173, -0.7210696732786085, 1.4672398875512056, 1.0965664646541267, -0.7963326221911142, 0.7739725406266248, -0.3537109488285577, 0.5859661840568968, 0.4392573816092033, -1.0174483445561833, -0.8127670088738501, -0.6422628706162601, -0.8544987052023164, -0.3390378411347763, 0.32456856658991234], [0.060138753483116536, 0.8733260861538247, 1.147014858224998, -0.4098517731816311, -0.18258639700953552, -0.2415331110413094, -1.455151226668646, -0.3218057545777284, 0.5061207789698311, 2.053347849850862, -0.5492852161597703, -1.5840245635461199, 1.5757158263144058, 0.4867591769882264, -0.25674551887376756, 1.0660259832195234, -0.9770986657313364, -0.26810251894916975, 1.1081558673283003, -0.49053286734825025, -1.0801062173094236, 0.3477879257612756, -2.0948624122047432, 0.5642100352249072], [1.204547688593266, -0.6759834389277901, -0.2836200499803297, -0.23777543231292342, -0.3796978538054217, 0.7773248806296257, 0.5075885124915551, -1.2407753036020013, 1.2479295264690844, -1.5120400337103665, -0.026151946122685954, -1.0278534603098912, -0.6043093456435061, 0.36011746100136327, 0.8609222097665638, 0.9655122625842942, -0.08703126914294512, 0.3971194538208067, 0.39322280694543227, 0.45404468820692817, 0.9985862244545675, 0.5983478114485162, 0.4137686611310158, 0.6946605800901382], [0.2682668336353214, -1.2716133828199885, -1.2829966554180616, -1.7419448928661951, 0.824659014597616, -1.2785946653535283, -0.12502387318973243, 0.8114146731737856, -0.4282750669597604, -0.7977720131318241, -0.9444650002522161, 0.47496860687463593, -0.6429964366099207, 0.17779279611404758, 0.26668647622069663, 0.47455117327827295, -0.6847099995111355, -0.05975321289388167, -1.5342923782907592, 0.5430223238536259, -1.156896340676059, -0.2919322198352621, 0.39449540542527944, 0.8966740678725412], [-0.5588721215714498, -1.7348290812256248, 1.1312454027788406, 0.31232769837364993, -0.4560299274228886, 0.7164561336147973, 2.1480940966592224, -0.46654563378426733, 0.8760853228846772, -1.3264749416865838, -0.13548738792672546, -0.44494121618132226, 0.6223646339967862, 0.6675361174805668, -2.417292420773927, -0.7080416871977807, -0.6588750285795276, 0.1810560204890475, -1.749644474654557, 2.00332969306333, -1.3317211025746694, -0.2782690570806178, -1.0425463571648188, 0.4622041605189958], [-1.0235641512517406, -1.1112838614900216, -0.03169489464970336, 1.8880023736999672, 1.3401836937569733, 0.4846105163205047, -0.6225167645470582, 1.0220447274471598, 1.227394972069764, -0.3110683125798259, 1.7705001546802317, 0.2507158226172294, 0.3612137132248432, -0.32477196014352316, -0.282372416741923, -1.5012522299698239, 0.32684632285201365, 2.1384330625927492, 0.35431393665023975, 2.6150247634425146, -0.19464700061175622, -1.0144857189485463, -0.3003582616966221, 1.1139741243735737], [-0.5600175892045978, -0.9041023934777304, 1.3400180735187388, 1.1724389950261342, 1.140818916125601, -0.2875063444857526, 1.3994054315088218, -0.005154101072567255, 0.39345733585410225, 0.5697354085844477, 0.09825983203861478, -0.10471973621726816, -1.4596738702308474, 0.7799473246436563, 0.48895170782184183, 0.8355926716168894, -0.17683774473468492, -2.000997294943111, 0.9350349658658715, -0.3824414449556033, 0.6287600144893313, 0.8849235107472447, 1.2913680695735066, 1.2246804085786953], [0.7713317792856365, -0.6855788690242641, -1.127426449340627, 0.24014774985972473, -1.3768671806238406, 0.788860732453409, 0.18521163039112679, -0.5518730360347288, 0.025498435713095645, -1.3829339873168283, 0.8104350537596565, 0.5849884064437609, -1.2876862564218232, -0.7369946669036449, 0.909474096424285, 1.3099348636777668, -0.06926228417688593, -0.43791680755710743, 0.7627457181765459, -1.6392765245809418, 0.002012157979654554, -0.5028948902165049, -0.6613542212814806, -0.4840992856443786], [0.9131894452691761, 0.4266598219416882, -0.39425634080098343, 0.9051874565899795, 0.261622930623418, -0.39231478639987605, 0.49154789026055884, -0.19383605162100428, 0.5909105374212559, 0.844784641681737, 0.815670929732229, 0.5821691781670523, -0.28807527011146544, 1.235560239451163, -2.1545296702330283, 0.06671463311464286, -1.252122517224617, 1.37718972712095, -0.07792629634386289, -2.0277198637893896, -1.2110367323968092, 0.5154479388828536, 0.4026212030144249, -0.22373686160170458], [-0.687290332478557, 0.7247590033622682, 1.637946294654503, -1.1926991636609663, -0.5710611267770389, 0.9778641453897423, 0.5742940731456159, 1.2366970178769436, 0.4867030236288274, -0.30779357940076063, -0.9350761036347869, -0.5790869923745114, 2.5027226044694895, 0.8950776477097374, 0.4293757965053619, 0.8064044309090471, -0.27590473703546603, -1.0537286633671261, 0.23225017804452036, 0.18070675573099804, 1.186439713785037, 0.09694776359259616, 0.257651966071198, 0.7035018437943112], [0.4660173801949805, -0.8605489401550119, -0.13280928064776185, -0.7739603244766616, -1.3851605422384148, -0.16076629736270212, 0.26957170062067043, 2.0446805569462336, -0.35479587556935416, 0.7596497818513394, 0.9073245583797827, 1.636913858435815, 0.2918439651907396, 0.35420944043077807, 0.4800079833341768, -0.003177985585780779, -0.4864409925029966, -0.6452726592108115, -0.6701499813314575, 1.1639713583826086, -0.7531636192880312, -0.6735674697045898, -0.8467548454070198, -1.0991310882618524], [0.7174036758861526, 1.9886838538963776, 0.4418253436328432, 2.0249174517046136, -0.2737687184476821, 1.275548668614732, 1.3679926216370495, -0.8419918303765803, -0.9435700795766585, 0.4433621894422311, -0.08628521111952932, 1.799345953585791, 1.1330568934606602, 0.959277033605666, 0.6529229522352213, 1.1143664614533824, 1.7572486437842512, -1.5433360170277093, -0.7870072782986803, 0.5600407299931328, 1.207650193013403, 0.8844351646919395, 1.1687739046859824, -0.2787016315585849], [-1.1922534233689999, -0.6910747700892242, 0.16031348021735814, 0.19069576465226368, -0.540809450894177, 1.0991608207241998, 2.5322782301490645, 0.028140290324569283, 0.7996212488335017, -0.3535364985106349, 0.5816596946215318, 0.5191705360055814, 0.001779236829823608, -0.03661520950121747, 0.5360711007193201, -0.017266591797441992, 0.6942495144175386, -0.9998102235768344, -0.13926857214459443, -0.3981890210362197, -0.6340156821797537, 0.6807618269757822, 2.373930964890105, -0.9065986381940256], [0.4362719667643165, -0.7027546521771693, -0.04470393407090505, -0.8875262165194343, 1.1000908684713122, 0.10409395141277875, -0.7138085893247865, 0.6489465110574203, 0.5812004024992653, 0.8075558473333018, -1.192048407011815, -0.3585874326983612, -1.3656881273125574, 1.7086216637054195, 0.985066585516992, 1.9229447285599666, 0.9812957371384196, 0.4423287141790645, -1.0861510858859431, 1.2321949554650051, -1.7241428829844945, 0.6527038559082529, 0.8894184006753028, -0.48434837724612884], [0.6650846950100799, -1.7763325515960855, -0.8356339815094362, 1.6103623384280865, -0.8966073650185443, 0.4520289920429078, 0.3568863041197671, -0.7986734917436802, -0.6667801586288836, -0.7650388954391787, -1.4047362191217854, -0.1889771595792556, -1.0249752261931893, 1.475296722533226, -2.0675211195583887, -1.0539985636593459, -0.1701590712462377, -0.27886569421095936, 1.0506983614162109, -0.16587002038390364, 1.3624952356361448, -0.074656653251825, 0.4093255718646914, 0.15821439301229376], [-1.6007393348254573, -0.4197247867563158, -1.519176237178971, -0.11540112230343541, -0.7331523053225119, -0.8792139040735429, 1.437850062696528, -0.0886738612069624, -0.24825826597627218, 0.9700795348074868, 1.3795495624133343, 0.2534875230175383, 0.3371864129517649, -0.7115987681326403, -0.6321873979221079, -0.2864405593057819, 0.010260546712398058, 0.6139124197884901, -0.4520920583479343, 1.7562649260522842, 0.4938487287465815, 1.1297288259632423, 0.05019361150222733, 0.3139909907479561], [0.33240213296009224, -0.49250641742449297, -1.3901150416123846, 1.0495409482111735, 0.6099694071163353, -0.275010732172585, 0.6900324576294457, -1.754790697439042, 0.046942942134379995, -0.24537425226411713, -0.34701512877794727, 0.9204167143101364, 0.8157410935673142, -0.13822947771165375, -1.170399171920277, 0.6200026700051692, -0.7982087489507452, 1.5027891506606204, -0.7091565851395442, 0.4609528083961453, -0.9863188579303767, 1.6533904727907622, 1.7175144814061283, -1.1102453885106696], [0.6580504275291192, -1.6318332257623254, -0.2660884291199862, 0.312526709555943, 0.27465228686810994, -0.5473044332081087, -0.4889163149763904, 0.7991976448788178, -1.471870822901903, -0.7906590549955408, 0.7731933083339223, -0.3330491103255447, -1.2447302700579088, -1.366390216599268, 0.8408602179542898, -0.8274011649258501, -0.06495966083139618, -0.2477997217683967, 0.3699935916952388, -0.03842292083537427, 0.9797743832133747, -1.458229985826706, 0.3515567601232764, 0.18089133956203063], [-0.4033653772701544, 2.230082925998928, -1.4522716961764341, -0.09999760220868394, -2.138377269802742, -1.9009365268895018, 0.22363128254563663, -1.0856123974455412, -0.020202549386193962, -0.6179954800389033, 1.3153666112792775, 0.4337057607739759, 1.5988349468404555, 0.09467325034202984, -0.07867536988719023, -0.1478292943386298, -1.3357650493936726, -1.0004177145453133, 1.1800983319030318, -0.06552570943431607, -1.8225614122803884, -0.8251569954661152, -1.4268400864233415, -0.0537328393070139], [0.4572438326543062, 0.3806524938492235, -1.2553288995589622, 0.29321009550569355, -0.09788966529467594, -0.05120848048016433, 0.5208052243788367, 1.3958402648131745, 0.3788312552333023, 1.1934720252466093, -0.04843833087082844, -1.986973798291104, 0.8611551392783604, 0.7491494290008752, 0.2519862677849316, 1.759615768757053, -2.073547423938281, -0.4477915313954167, -0.45672216640506014, 2.5260269850070998, 0.5056231143337896, -0.5518029642227662, -1.4659348430803085, 0.20047966563006714], [0.923371179344928, -1.1180805821787565, 0.23800441264822406, 0.7587549963331218, 0.18712108566181368, -1.136602135580991, 0.1242183570261479, 0.8603226827415346, 0.3177455127568094, -1.2417972389021392, -0.4167267259013053, -0.39837860485718224, 0.2545230142147882, -0.5483135700919423, 0.6828588511980507, 0.481703981371954, -1.175516524645201, 1.8462001822724454, -1.1970479725974592, 0.5280331930294945, 1.0516001056922377, -0.7699723927238724, -1.5290253329534984, -0.4654695235018534], [-1.096734368384377, 1.2322001710183796, 0.10798595200243583, -0.4116480012932239, -0.2303566854818057, 2.0869422711539887, 2.8343088738649853, -0.0005263680257796906, -0.4258531062457392, 1.360005358868859, 0.9401597625823287, 0.8076914342044658, -2.2722321503857903, -1.0698735528617482, -0.6940451479769713, -0.9039289885667522, -0.01448234302152101, 0.9137894354840449, 0.39275150595786107, -0.4933670133352604, 0.7043472881754225, -1.3010767187414456, 0.25141534707190494, 1.3513508551176863], [-0.1596545206199085, 0.6447730400249996, -1.1759199559613265, -1.2547800942321958, 0.8607068200847058, 0.39047624334409115, -0.234471662026735, -0.16260492135418406, -0.34388307367868903, -1.0071700119155533, 0.17591972914923043, -0.10456111285660487, 0.5588047597334894, -1.0320954787390066, 0.24938204140401843, -1.3450590386459482, -0.10646080738175755, -0.19250777228082386, -0.11935588751784354, 2.215665593995372, -1.5253916083369206, -0.42971685216814903, 1.0479146529798813, 0.4621422245201658], [-0.8614134929843876, -2.1639346621283972, -0.08026872004886076, 0.6985007898716441, -0.6906150433996975, -0.5285954449251115, -1.2642333040413547, -0.36685105610110774, 1.203830849897985, -2.5746816313596543, 0.0059951048568076095, 0.7292735622977058, 0.4185263677040696, -1.1762761933970571, -3.053579997253009, 0.6230341885382332, 0.6457549511574233, 0.6750357794992473, 2.035886211743304, 0.5750946116243775, 0.07401801461430518, 1.0145249120862565, 0.19835618011818598, 0.31397268642272036], [-0.4107699952368377, 0.4788080551820565, 0.8453972757705251, 0.8790179536568203, 0.9015382868194237, 2.008468936324055, 0.253463193773182, 0.09979817267479804, -0.9683820488687565, 0.5535200971371009, -0.5041114477880755, 0.17450179331127227, 0.6047632094373687, 0.24151898037629033, 0.2795240932824648, -1.0743082237922772, -0.21389207911017757, 1.6542442425518633, 0.29150865741400966, -0.44329748525303575, 1.6562257959401276, 0.8575601393658112, 1.1062951807794104, 0.3593182951522855], [-0.5627093539647138, 0.8840458366673761, 0.05246719615655822, -0.05673832093233229, 0.1804253675567453, -0.5785423974263098, 0.9758944618556312, -0.2037610509473997, -1.562711569244026, -0.7942111214567351, -0.7912912267817622, -0.9814038941434211, 0.7462066896765024, 0.5323153704444863, 0.6506942208291031, 0.22100275338468664, -1.090772103585635, 1.1291100250234891, -0.8503316969115075, 0.4370866375075327, -0.3156323691884977, 0.5191704833336112, -0.9304877962768714, 2.0704788901660853], [1.8912515646516896, -0.9778463858171581, 1.3909081068531386, 1.621141254779614, 0.7136396876311739, -0.5855233883743254, 0.42586108886259305, -0.536321400969193, 0.4270627945455483, -1.7844886999340763, 1.4693708798313325, 1.4447505347261156, -0.6430955794983745, 0.27127428376272644, 0.9288795676570447, -0.21704564870962403, -0.42548598388275005, 0.28484022235094314, 0.3318276150005807, 0.5173559254688929, -0.028225923823387313, -1.1097743055318676, 0.17771594944549862, 0.27779042756064415], [0.26276383083556193, 0.5937023769153246, -0.2866136645736805, 0.2801537197314306, 0.19798546024347813, 1.3811261507117374, 0.7169453379803727, 0.4223281315060462, -1.2526048669870387, -0.5603310668001448, 0.10744934197680979, 0.8386095145790009, 0.3772631905938668, 1.4146588726830758, 0.8990326503085424, -0.3717401483340798, -0.6595938804806899, 1.0163007846106922, 0.08023300825329903, 1.8948222944969366, 1.5106759371158733, -0.22958661457350946, 1.3515140926542946, -0.47868842903103465], [-0.19591892971980948, 0.08007964647869109, 0.6283132101521774, 0.05152027913923359, -0.5987544174073879, 0.22533108594493714, -1.4328894690536096, -0.14607986025891406, 1.1516722844926508, 2.0739732248027494, -0.001948698912286272, -0.16889558339889724, 1.0494146940850022, 0.9453121881042196, -0.9987140977778239, -0.30739846953420025, 0.13128685344686009, -0.4563584448560026, -0.6479180365303142, -0.4812450430263863, -0.38130193644001936, -2.9529860732520246, -0.6802429960426044, 0.7541532722581417], [-0.8391197834985267, 0.6177019881906769, 0.06554058757024901, -1.0366689023970184, 0.3962361539947123, -0.6295430558007622, 0.4804835678458905, -0.751682722356516, -0.9362352449621236, 0.09999450301086218, 0.4942983643370931, -0.7518240918014624, -0.9723713960809014, 0.25433320000536935, -0.820799939497847, -2.1590167602527655, -1.716656282451725, 2.677020360145732, -1.435927700557987, 0.8438850300235138, 1.5268518484834501, 0.266950887874082, 0.546877023916957, -0.24112913381544904], [-0.5321153240531996, 0.44036304187659253, -1.203356155361223, -1.1508790686665695, -0.2003633045574528, 0.8524901371240186, 0.9296458838831806, 0.6429243118815442, 2.0308404406040226, -2.1355239624492124, 1.25752950903108, 0.5344815804275276, 1.0950244018651107, -0.4116480714513111, 0.15544651542135432, -1.643061887187606, 0.9297746559409857, 2.2176023052299554, -0.48842080232309854, 0.03285645015911414, -0.22662896670575455, 0.1742052898339339, 0.6552299459366949, 0.42960924435200354], [1.2144818055969309, -0.15138406363508852, 0.893464661381113, -0.6683645040336428, -0.6455248780131436, -1.1774472975408667, -0.3765572577464085, -0.10844232230867654, 2.284594010232462, 0.13014442620957115, 0.011452351969878014, 1.8379675099167563, 0.028843127720184936, 0.16725576475440268, -1.5455188921134442, 3.4438775293176054, 0.864845771344374, 0.846918279250483, -2.1486115815527076, 1.1009709262189573, -1.8787952230478209, -1.4365514451145969, 0.901977103688119, 1.5601653689002468], [1.7202836981584269, -0.8735890182749582, 0.12318481537914668, 0.9335688917359397, -0.09470197383833452, -1.8245119372424152, 0.6882654224628717, -0.8511397534751067, -0.02595626095988922, 0.3865759933459769, 0.24053960585228612, -1.5435181058931309, 0.07931093042873465, 0.310665755148268, 0.1718001491134137, -0.14843685814442603, -2.3438924358506315, -0.7105266424191865, 0.18389631818198524, -1.6957988091777758, 0.3599610829083933, 0.2770441206721446, 0.7559049568721622, -0.3734659852773203], [0.5180755786624973, 1.1564493252615338, 1.0259602071397622, 0.1041171839631317, 1.6871416606273206, -0.4416505187337704, 0.3741781624275362, -1.342663827431335, -1.2852612041169187, 0.1776865545545487, -1.677115658691718, -0.557465548114556, -0.915508244380352, 1.4390656571618365, -0.4737711557016904, -0.9188919039033935, 0.8398842346879712, 0.33653206020088194, -1.1026192553925167, 0.09348628661323743, 0.9778031953651637, 1.2273189547038397, -1.0854392143656215, 0.7107353460681635], [0.8286386993150319, 0.8522328954634064, -0.12992772395534177, 1.2191517832422953, -0.7662769947101477, -0.4860084123439148, -0.16617299986700343, 0.2379469378054989, 0.41276214150020996, -2.0483346373103637, 0.827918868752634, -1.833762785892593, 0.7000099347590205, 0.3205173463673852, 1.3553724714673794, -1.6192189949494702, -0.3799055735737299, -0.17889196839453872, 0.8526582174537694, -0.5142947254965524, -1.7170629528258234, -2.3765089499973002, 1.3846838957827943, -0.36331521396524386], [-0.9907625614002684, 0.15603694339086752, -1.2304626916844712, 1.2291489002950557, 0.8407442047945329, -0.5738209850825974, -0.13964108005616033, 1.6038351704749445, 0.12267316082561448, 1.3473176361716426, 0.9395031051178779, -0.9217934433699219, -0.8982910351666276, -1.0815791023852923, 1.6232846540588803, -0.6965566003126924, -0.7454946143300334, -0.26341636829067977, 0.966345528193774, 1.7717755389408418, 1.5427701256778796, 0.19337931887212345, -1.660837603179577, 2.286699273888557], [0.13718577635153556, -0.19244254874579328, -0.025842540966982856, -0.19150368006052967, 0.4222326862386023, 1.3701583993040758, 0.5019964634997106, 0.9599590115573683, -1.6367044591797375, 1.0564270151462636, -1.2507765213480588, -0.31793521989153334, 0.2861511823160577, -1.0195473613987607, 0.03076499120063344, -0.3341920244930749, 1.2848318959078606, -0.030569816116258176, 1.6220225143002318, 1.0654888201693047, 0.6873328388842513, -1.0573766879309525, 0.041216095812032734, -0.7347877783806155], [-0.19494304654862177, 0.5560959388547321, -2.1530958067832393, -0.5659127071752026, -0.5815481591245798, -0.2730349121431681, -0.6158510954903528, -0.7967581585404807, -1.0639442110106372, -0.7087275012022277, 0.4195137532902852, -0.2909428616095156, 1.5371732878923763, -1.7822097701272814, 1.4668236875783343, 0.5038693501149036, 0.6755269734983518, -0.33255331559490997, -0.21531436125625336, -0.2734078679346865, 0.6144797643460796, 0.06152971013046412, -2.107434868665137, 0.06338550722962974], [-1.633597135319264, -1.151889987535453, 0.3535591991576274, -0.7651466382293348, 2.6626052432198897, 0.25945662847436346, 0.025056017488638622, -0.6855884569140843, 0.5419203349303238, -0.34630615298048467, -0.23995573173164447, 0.10048857950457481, 0.8956836477752219, 0.40540934958601405, 1.3743008829432595, 0.3210811078282689, -0.010713322375406882, 0.7675252292912571, -0.21487810982722477, 0.6727223287459099, 1.564742395413101, -0.06337281942263495, 0.037108051831401534, -1.2729480964583229], [0.9805435345615232, 1.8830707710863397, 0.6548587676713027, -0.056727078611541255, -0.9467331751321708, -0.9704026196521901, 0.23626532766294375, -2.144354534185105, -0.5444155363257086, -1.4141467872568334, -1.1608501346039901, 1.038282381802644, 0.2880605363643374, -1.2524649448108505, 0.14427517341674068, 0.8120487273708096, -0.1699407630110869, -1.0807470015447755, 2.8113648900022805, -0.21470953694660566, 0.8733749079372141, 0.09687463322652272, -0.39174213494345095, 0.8747661599751323], [0.15053017336677516, 0.17762543433046207, -0.3167765436909415, -1.4858828932986488, 0.3431039206765988, -1.0077388879463727, -0.399574541729827, -0.014195472957983318, -0.6857377299257189, -0.7351220897392704, 0.6006962364542708, 0.319288612092864, 1.5650405459652825, 0.19780017793764532, 0.3791351567616494, -1.5800879353374535, 0.6175469136938865, 1.4018188201591213, -0.223357581629579, -1.043170100831104, -0.5231756353018047, -0.5740896699756604, -0.23078436272929195, 0.6917514771047006], [-0.3930016705716324, -0.2646526280251266, 0.04639910283531632, -0.04225529554496808, -2.252771808383685, 0.951177807359005, -0.16683644729083152, 0.03365125698884185, -0.08233791270049462, -0.16638486560100135, 0.47417229043445464, -0.4924196183317934, 0.8258557916400451, 0.0065278609248156745, 0.07538032932728217, 0.7902775393187768, -1.3501591078678812, 0.9720221145460445, 0.49890236071385874, -1.6239128937885348, 0.056615609744051186, 0.6056858883299077, 0.2652009672609911, -1.3475358051968638], [0.6241331170903546, 1.516269924005341, 0.42947310522621424, 0.8837391172647872, -0.25717162215189604, -0.39935833133876014, -0.3100834730547842, 0.6301753108876438, -0.95413180906608, -0.12521336792352192, -1.4827972761970714, -1.3089860532259339, 0.8158151526397242, 0.30036284590850854, 0.7818800444625297, -2.397314132275827, -2.701974740202055, 0.5711746872995563, 0.2857014320367289, 2.159480137053656, 1.6972465497125118, -1.1116878810448863, 0.20385503888292159, -0.6906557143676898], [1.3207385327578187, -0.426642010370688, 0.16374472270095813, -0.20700921260057684, 0.9609288295502921, -1.8634266733558724, 1.060584542146502, -2.647699377694163, 1.3583001864298834, 0.1278404991172176, 0.871859198539998, 0.4801625810597723, 0.3999613799817362, -1.9339103930841424, 0.8180575592634312, -0.6377879201616375, -0.5088105522307542, -0.2807615358573942, 0.7952096616171173, 0.8146020694481958, 1.5632259608974306, -1.2567218541195533, -1.3607159197312622, -0.9748897559910498], [-0.9542659309248358, 1.7201232784505758, -0.6590969427052227, 0.1929052389402248, 0.3954200817411576, 0.8426096591923461, 1.8164947037320751, -0.6022598970809245, 0.00401234226300417, -0.6096217871517479, 0.8844745768299381, -3.341230086058734, 1.4228057295606056, -1.7047666006037447, -0.6105725500900058, 1.2466535227133817, -1.1585261875350552, 0.15492786006248213, -1.0387448706643496, 0.46944821555287525, -0.8050511912374886, -1.6131610793142928, -1.44654778341017, -0.40006412149525544], [-0.8656397201061257, -1.0752306162624339, -0.21667808460754767, -0.6150130050521206, -0.4634267149316134, -1.671617680721367, -1.2434754622968236, -2.4139078199877853, 0.8214889565279087, -0.613941656520188, -1.5820222607200056, 0.6395035264295365, -1.5800388620150163, 0.9446422122092223, 0.37998739433406886, 0.829575433932588, 1.2317851139011498, -0.1804187921873793, -0.4860492771991853, -1.717483413987339, 0.7012276035051652, 0.47665200563473886, -0.6524306294608286, 0.21827744741728344], [-0.5048899257611775, -1.5945020055433203, -0.9530505581168136, -1.3231183063693757, -0.7084959936950224, -1.7299783225424037, -1.0150970903142904, -0.02370868714694386, -0.11059230933768695, 0.4883315899715938, 0.14385308820264475, -0.957819713824452, 0.7306633271763298, 1.610613402491829, -1.2518914859784231, -0.984172853047834, 0.6551246436495648, -0.6004535352086321, -0.5263720498515118, 0.47668513039540983, -1.0143425944146327, 0.4009662326658537, 0.6074514999059617, 0.8982047529807714], [0.27078038756783324, -0.13708043747834361, 1.60164114028107, -1.4611982742697076, 1.4003044466700527, -0.0076322818735365386, 1.3956340886854561, 2.4265734541214496, 0.7978091431811815, 1.1401441144998132, 0.5578646697577814, 0.2308220311929396, -1.0023007557864059, -0.49787087686827, 0.5273618150768414, 2.0470171099910086, -2.2059389251827004, 1.310403977739092, 1.7833647248310405, -1.612850146101293, -1.718207033486729, -1.4117242998938055, 0.4318555604989401, -1.3023001765669031], [-0.0908873549729186, 1.0901844467825936, 0.23753365144757313, 1.0899305666606287, 0.8697022609451874, -0.32508258884386854, -2.4324782706766057, -1.5107329727346206, -0.6354887511536867, 0.21331954757546479, -1.3188298420673292, 0.4721003411997783, -1.8615919059895034, 1.1051168028682692, -1.0715342257068323, -0.594278300366497, 2.6105182253458823, 0.493279233026609, 0.9240009386024617, -0.2399768859018756, -1.182028480611308, -0.6922607270920168, -0.1852411384954025, 0.22822644051966562], [0.42868391575837167, 0.14964401707110678, -1.5095837988303031, 1.2047055530592152, 1.4970653901434567, -0.1168651438370878, 1.9614370634845797, 1.2092020430113632, -2.544738888139415, 0.5029200669088288, -0.7080503756528364, 1.295937085745649, -0.05176216681455164, -0.69425564692763, -2.450777865141002, 0.09268944473768528, -1.2870957544653951, -0.4106784539932366, 1.0647996918795029, 0.3238155887758333, -1.079391609493611, 0.5866684623339122, 0.12871799676512793, -1.2089148864111756], [-0.27383899053234756, 0.34409393429479984, -1.2940989946089534, -1.2678662621235692, 0.4078085601612056, -0.3189981181897046, -0.26729503673537514, -1.8327870450864503, 1.3677824605876563, -0.4068539595144059, -0.6056790106315396, 0.6594055795508778, -0.28487993359624353, -0.1851298596329512, -0.9247312512890604, 0.12499595432975157, -0.7625795604634811, 0.15004363622491343, -0.06736042619611468, -1.1875502510377733, -0.4695383405944831, -1.2240832299746056, 0.7704284975545406, -0.27382807550072885], [0.32571183870829845, -0.21431824420564619, 1.8420367568572145, 0.4158528085950681, 0.5698993284318303, 1.002810846396932, 0.0649137223479667, 0.3528105504195828, 2.135955071866648, 1.4302248915531541, 2.107995898825237, -0.12565673462032798, 0.501065145090885, -0.143275385432156, 0.3696877735268516, -1.0065051611054985, -0.748290445882727, -0.8353233965993047, -0.033526752440445555, 0.5085718372120009, -1.3613708263842172, -1.2361603852677456, -0.08152050592583035, 1.328240442128288], [-0.7828889491171322, 0.4478527212664073, -0.9048646359834495, 0.06424666864976819, 0.28172706872539754, -1.1815885117482414, 0.20794754217581288, 0.1881219193323533, -1.4001276679277987, 0.6951712939326086, -1.571662547877997, 1.4900355161209942, 1.6000884077838828, 0.9665721187671859, 0.3442438002087676, -0.40113146275964817, 0.11779879070706196, -0.399840427075402, 0.26914535064376705, -2.2788610135569063, 1.9039433055365393, 1.794682932205569, 1.7374801715010413, -0.10879107022172475], [-1.1363602590230175, -0.6513555588644221, 0.3094018392847547, -0.5532033853238959, 0.849590600291918, -0.7185392344206291, -1.3842083514222496, 0.6965106085824994, 3.27459288232221, 0.8729176359888148, -0.8440307459684068, -1.2275692054551541, 0.866978199735288, -1.9643952112817578, -0.748219741880082, 0.8516952452153773, -0.4611854248835212, -0.0722586052478628, 1.3684406929356265, 0.5206506542079741, -0.012645966583616065, -0.8933164595857567, 0.44455414913011065, -0.26039319128857863], [1.5157265496984302, 0.8728110081266853, -0.8462583760921641, -0.36392924251180153, -2.065223342758186, 1.3852321703812775, 1.0346178807156567, 0.19539132030948728, 0.6429803677296828, 0.501727387835736, -1.308409275149849, 1.0429560511255438, 0.1360262448431598, -1.692695788184563, 1.2225128768034843, 1.6770793975340716, 1.0277631899368067, -0.23418283828777556, -0.8459599177351614, -1.070991023721158, -0.8776066158824753, -0.3722758794793219, 1.4294679838352415, 2.0861185359197645], [0.073251716076827, 0.38488237845535217, 0.28685734289242554, 0.7168044155700585, -0.6722158477333848, 2.222648135256079, 0.4600930749187397, -0.18029808889685617, -1.073794735684483, 0.2908988981921731, -1.0778956573941265, -0.07412841071210763, 1.6888992021926985, 1.4311494844375348, 1.7792254691833072, -0.739768271228762, 0.7002803918490231, 1.7042392741695016, -0.21870366441615127, 0.12375743482759334, -0.5649432204543425, 0.049532593306264534, -0.363030839385977, -0.9904749383193591], [0.22873032052662917, -1.2342435313549414, -2.2772327993779995, -0.06319373838715557, 0.2482195331143239, 1.1950005327232054, -0.6302424897432628, 0.14888064912354682, 1.2114674583750202, -0.2582436003607763, -1.1314716691290434, 1.1887872443678191, 0.3097821683297375, -0.7849521772829486, -0.2183955964876234, 0.24290705513233915, -1.3712846585291936, 0.5099932518920517, -2.139808297255595, -1.293060896193654, -0.12820896464628606, 0.17142603550950358, -0.9493936110229617, -1.179796437390834], [-1.5548914171047514, -1.8114943418110327, -0.14976695514741406, 1.2168985673861283, 0.06962553116060298, 0.653200249297122, -0.17267338629309506, -1.0555887848859145, -1.2195925053835415, -1.9585089645675533, -0.9750579406564582, -0.6717718654773079, 0.13360518946621577, -0.8082220508610871, 0.02915925913756924, 0.7044207857649196, -0.6405912563243569, -0.08521010414637316, -0.6035871397978826, -0.4381009512116304, -0.367644139424599, -0.20790770714544923, 1.0478793631611039, -2.194266127634857], [0.03180204430458695, 0.17192291039329557, 0.25437327437058266, 1.1922833746056205, 1.7875152773704408, -0.1736321153816844, -1.2513815717165138, -0.16516593851176692, 0.8908470480431324, 0.9626052224288325, -0.9151437737230648, -1.4751716729633186, 1.7199708636502755, -0.48768265669760236, -0.6454368935146322, -0.544604882674253, -0.9935316669557376, 0.4201401020122474, -0.3811653107273479, 1.5271316813044542, 0.2614441151862081, 0.690173140872131, 2.313960711154175, 0.34225613865101134], [-1.4652796929501575, 1.3156466700503835, -0.1421828797089852, 0.06318311657571231, 0.025950396256956637, 0.9678031797626564, 0.25725969061731513, -0.04558888959302406, 3.1681297535358475, -0.5271240230316634, 1.6005241974984727, -0.5629182851497392, 0.4213898652941859, -0.9169965661506071, 1.2932442055926059, 2.4832064477109412, -1.545837488821332, 1.308533918660569, 0.5693560014919663, -0.5337792071624924, -1.0080230577409852, 0.2793347900549402, 0.7818164156580837, -0.1741291080032632], [0.37063189816080716, 1.2661457830046123, -0.867353181704107, 0.4036104026575054, -0.3821707753089814, 0.19680807365121444, -1.1961827299149332, 0.8003355613985851, -0.7811726888344273, 0.6883224881903993, 0.7028151871396049, -0.0864502695669285, 0.49457639580486357, -0.34227800733716196, 0.668256950297179, -0.7203983888804039, -0.6422699454400044, -1.4393796897323097, -0.006042469425224397, -1.2674655797872652, 2.01517190268147, -0.9543660900858043, 1.0633393754973517, 2.8377629510825946], [0.7240001253162798, 0.4823229918019595, 0.2629249526286842, 0.057106036049227156, -1.6317817372594736, -0.3448565129781812, -0.15020475169205635, -1.1225971593281838, 0.8475043635037273, 0.8674684199131313, 1.7482630318399057, 2.77142954478992, -0.19437570883007207, 0.24695435719340755, 0.07852462363974899, -1.426903356405588, 0.4103755838328061, -1.399802665735327, 0.28445483941709676, -1.6391251942360794, -0.06323747897914671, -0.2557077171403794, 1.3260834604207072, 0.403106552474286], [-0.15087533141528076, 0.24712357782076821, 0.0017021007716597344, -0.3193723393999212, 0.8805313935108791, 1.621892350529703, -0.7210379689203837, -0.47560422247403905, -0.5717855896623818, 2.753439089016461, 1.8076170576434074, -0.2531217708202703, 0.6444079986937657, 0.8570312034593095, 0.1471632573046589, 1.1604997879246748, 0.15245736249952618, -1.5840551311388555, 0.3073006416405574, 0.5559768024283752, -0.9833545275628942, 0.25733252537935625, 0.07226876655218559, 0.9980983399227581], [2.0105789134010794, 0.5364143804040064, 0.9979110717318387, 0.5003444189329423, -0.23541381301162298, -0.17676467474930213, 0.3837504081434573, 0.7563985647577535, -0.9699940208463993, 0.5185731510582134, 0.010274185851901705, -0.44476414594385216, 1.3922120603421424, -1.4243854829861042, -2.050051520559021, -0.12391010641375429, 1.8288873078395946, -0.577326734504618, -0.13951541902979123, -0.07559254202210916, -0.035664588208681326, -1.0775232519784872, -0.6203748567272815, 1.2279495687122541], [-0.9422558025998581, -0.011330219119929397, -1.0171876538388465, 0.4369580326036237, -1.281599682719651, -0.4005686279309424, -0.609271770502256, 0.7435442375206203, -0.6017376058674959, 1.1247337595525986, -0.0035216423466111124, -0.8262677906505368, -0.2794690391703963, -2.70422433237907, -0.012419920654653038, 1.201793886475494, -0.857247301912199, 1.786541740600822, -0.2369601001013938, -0.5333861476943383, -0.5304438006071825, -0.0014655023401566273, -0.8433504633768608, -1.1554263554313606]],dtype='float64')

tree_NEAR = [(1, 2, 3, 4, 5, 6), (7, 0, 8, 11, 9, 10), (0, 24, 20, 23, 21, 22), (8, 20, 12, 0, 13, 14), (11, 23, 0, 19, 17, 18), (9, 21, 13, 17, 15, 0), (10, 22, 14, 18, 0, 16), (-1, 1, -1, -1, -1, -1), (-1, 3, -1, 1, -1, -1), (-1, 5, -1, -1, -1, 1), (-1, 6, -1, -1, 1, -1), (-1, 4, 1, -1, -1, -1), (-1, -1, -1, 3, -1, -1), (-1, -1, -1, 5, -1, 3), (-1, -1, -1, 6, 3, -1), (-1, -1, -1, -1, -1, 5), (-1, -1, -1, -1, 6, -1), (-1, -1, 5, -1, -1, 4), (-1, -1, 6, -1, 4, -1), (-1, -1, 4, -1, -1, -1), (3, -1, -1, 2, -1, -1), (5, -1, -1, -1, -1, 2), (6, -1, -1, -1, 2, -1), (4, -1, 2, -1, -1, -1), (2, -1, -1, -1, -1, -1)]

tree_BITS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576, 2097152, 4194304, 8388608, 16777216]

tree_EXPL = [0.0, 0.48288167447146463, 0.6079253029015589, 0.6828978130589752, 0.7358090198841213, 0.7763683954465932, 0.8090761238240858, 0.836375594228512, 0.8597362082731564, 0.8801077350433849, 0.8981380571879648, 0.9142880273681173, 0.9288966378720837, 0.9422201895961331, 0.9544569595590905, 0.9657633489429293, 0.9762648047228328, 0.9860634154841511, 0.9952433233092249, 1.0038746619093255, 1.0120164761752446, 1.0197189226986707, 1.0270249530749318, 1.0339716188218364, 1.0405910952365787, 1.0469114935802484, 1.0529575118321992, 1.0587509609076813, 1.0643111937809588, 1.0696554581691944, 1.0747991884946708, 1.0797562492071198, 1.0845391388406984, 1.0891591621433832, 1.09362657606929, 1.0979507142384102, 1.1021400935514127, 1.1062025059327771, 1.1101450976147276, 1.1139744379311078, 1.1176965792375535, 1.1213171092918028, 1.1248411972004377, 1.1282736338539967, 1.1316188676222818, 1.1348810359588055, 1.1380639934622585, 1.1411713368593757, 1.1442064273042756, 1.1471724103316066, 1.1500722337524991, 1.152908663741752, 1.1556842993304588, 1.1584015854893421, 1.1610628249634913, 1.163670188998285, 1.1662257270784, 1.1687313757865043, 1.1711889668750657, 1.1736002346333756, 1.1759668226220934, 1.1782902898391248, 1.1805721163732912, 1.1828137085958184, 1.1850164039340942, 1.1871814752672352, 1.1893101349787283, 1.191403538697633, 1.193462788756532, 1.1954889373914777, 1.197482989706617, 1.1994459064238792, 1.2013786064360887, 1.2032819691800765, 1.205156836844738, 1.2070040164275848, 1.2088242816520436, 1.2106183747566275, 1.212387008166083, 1.214130866053694, 1.2158506058031178, 1.2175468593773688, 1.219220234601926, 1.22087131636831, 1.2225006677639658, 1.224108831133768, 1.2256963290780478, 1.2272636653916178, 1.2288113259479225, 1.2303397795321018, 1.2318494786264547, 1.2333408601515223, 1.2348143461657528, 1.236270344526483, 1.2377092495147728, 1.2391314424264197, 1.2405372921313318, 1.2419271556032505, 1.2433013784216906, 1.2446602952478212, 1.2460042302758845, 1.2473334976616433, 1.2486484019292416, 1.249949238357765, 1.2512362933486987, 1.252509844775401, 1.2537701623156394, 1.2550175077681536, 1.256252135354159, 1.2574742920046393, 1.2586842176342201, 1.2598821454023663, 1.2610683019625983, 1.2622429077003792, 1.263406176960283, 1.2645583182630136, 1.2656995345128181, 1.2668300231957914, 1.2679499765695486, 1.269059581844714, 1.2701590213586422, 1.271248472741764, 1.2723281090769318, 1.2733980990521128, 1.2744586071067565, 1.2755097935721533, 1.2765518148060697, 1.2775848233219425, 1.27860896791289, 1.2796243937707883, 1.280631242600643, 1.2816296527304816, 1.28261975921697, 1.2836016939469526, 1.2845755857351047, 1.2855415604178684, 1.2864997409438454, 1.2874502474608034, 1.2883931973994447, 1.289328705554084, 1.2902568841603659, 1.2911778429701557, 1.292091689323723, 1.2929985282193348, 1.2938984623803682, 1.2947915923200475, 1.2956780164039086, 1.2965578309100787, 1.297431130087471, 1.2982980062119716, 1.299158549640705, 1.3000128488644591, 1.300860990558336, 1.3017030596307073, 1.302539139270538, 1.3033693109931443, 1.3041936546844455, 1.305012248643771, 1.3058251696252778, 1.3066324928780313, 1.3074342921848017, 1.3082306398996217, 1.3090216069841607, 1.309807263042949, 1.3105876763575015, 1.3113629139193852, 1.3121330414622583, 1.3128981234929296, 1.3136582233214702, 1.3144134030904082, 1.315163723803046, 1.3159092453509265, 1.3166500265404824, 1.3173861251188914, 1.318117597799176, 1.3188445002845612, 1.319566887292128, 1.320284812575778, 1.320998328948538, 1.3217074883042264, 1.322412341638501, 1.3231129390693124, 1.3238093298567788, 1.3245015624225072, 1.3251896843683728, 1.3258737424947826, 1.3265537828184286, 1.3272298505895632, 1.3279019903087965, 1.3285702457434412, 1.329234659943415, 1.3298952752567192, 1.3305521333445012, 1.3312052751957164, 1.3318547411414068, 1.3325005708686002, 1.333142803433848, 1.3337814772764094, 1.3344166302310978, 1.3350482995407915, 1.335676521868627, 1.3363013333098808, 1.3369227694035497, 1.337540865143639, 1.338155654990166, 1.3387671728798907, 1.3393754522367767, 1.339980525982196, 1.3405824265448814, 1.3411811858706326, 1.3417768354317898, 1.3423694062364744, 1.342958928837606, 1.3435454333417052, 1.3441289494174826, 1.3447095063042251, 1.345287132819983, 1.3458618573695629, 1.3464337079523339, 1.3470027121698511, 1.3475688972333, 1.3481322899707706, 1.3486929168343635, 1.3492508039071296, 1.3498059769098545, 1.3503584612076887, 1.3509082818166243, 1.3514554634098281, 1.3520000303238333, 1.3525420065645883, 1.3530814158133764, 1.3536182814326003, 1.3541526264714407, 1.3546844736713899, 1.355213845471664, 1.355740764014498, 1.3562652511503264, 1.356787328442849, 1.3573070171739923, 1.3578243383487592, 1.3583393126999808, 1.3588519606929628, 1.3593623025300356, 1.3598703581550091, 1.360376147257532, 1.3608796892773611, 1.361381003408543, 1.361880108603507, 1.362377023577074, 1.3628717668103845, 1.3633643565547442, 1.3638548108353918, 1.3643431474551913, 1.3648293839982473, 1.365313537833451, 1.3657956261179505, 1.3662756658005557]

tree_INV = [0, 1.0, 0.7071067811865475, 0.5773502691896258, 0.5, 0.4472135954999579, 0.4082482904638631, 0.3779644730092272, 0.35355339059327373, 0.3333333333333333, 0.31622776601683794, 0.30151134457776363, 0.2886751345948129, 0.2773500981126146, 0.2672612419124244, 0.2581988897471611, 0.25, 0.24253562503633297, 0.23570226039551587, 0.22941573387056174, 0.22360679774997896, 0.2182178902359924, 0.21320071635561041, 0.20851441405707477, 0.20412414523193154, 0.2, 0.19611613513818404, 0.19245008972987526, 0.1889822365046136, 0.18569533817705186, 0.18257418583505536, 0.1796053020267749, 0.17677669529663687, 0.17407765595569785, 0.17149858514250882, 0.1690308509457033, 0.16666666666666666, 0.1643989873053573, 0.16222142113076254, 0.16012815380508713, 0.15811388300841897, 0.15617376188860607, 0.1543033499620919, 0.15249857033260467, 0.15075567228888181, 0.14907119849998599, 0.14744195615489714, 0.14586499149789456, 0.14433756729740646, 0.14285714285714285, 0.1414213562373095, 0.14002800840280097, 0.1386750490563073, 0.13736056394868904, 0.13608276348795434, 0.13483997249264842, 0.1336306209562122, 0.13245323570650439, 0.13130643285972254, 0.13018891098082389, 0.12909944487358055, 0.12803687993289598, 0.1270001270001905, 0.1259881576697424, 0.125, 0.12403473458920847, 0.12309149097933272, 0.12216944435630522, 0.12126781251816648, 0.1203858530857692, 0.11952286093343936, 0.11867816581938533, 0.11785113019775793, 0.11704114719613057, 0.11624763874381928, 0.11547005383792514, 0.11470786693528087, 0.11396057645963795, 0.11322770341445956, 0.1125087900926024, 0.11180339887498948, 0.1111111111111111, 0.11043152607484653, 0.10976425998969035, 0.1091089451179962, 0.10846522890932808, 0.10783277320343841, 0.10721125348377948, 0.10660035817780521, 0.105999788000636, 0.10540925533894598, 0.10482848367219183, 0.10425720702853739, 0.10369516947304253, 0.10314212462587934, 0.10259783520851541, 0.10206207261596577, 0.10153461651336192, 0.10101525445522107, 0.10050378152592121, 0.1, 0.09950371902099892, 0.09901475429766744, 0.09853292781642932, 0.09805806756909202, 0.09759000729485333, 0.09712858623572641, 0.09667364890456635, 0.09622504486493763, 0.09578262852211514, 0.09534625892455924, 0.0949157995752499, 0.0944911182523068, 0.09407208683835973, 0.0936585811581694, 0.09325048082403138, 0.09284766908852593, 0.09245003270420485, 0.09205746178983235, 0.09166984970282113, 0.09128709291752768, 0.09090909090909091, 0.09053574604251853, 0.09016696346674323, 0.08980265101338746, 0.08944271909999159, 0.0890870806374748, 0.08873565094161139, 0.08838834764831843, 0.08804509063256238, 0.08770580193070293, 0.0873704056661038, 0.08703882797784893, 0.086710996952412, 0.08638684255813601, 0.08606629658238704, 0.08574929257125441, 0.0854357657716761, 0.08512565307587486, 0.08481889296799709, 0.08451542547285165, 0.0842151921066519, 0.08391813582966891, 0.08362420100070908, 0.08333333333333333, 0.08304547985373997, 0.0827605888602368, 0.08247860988423225, 0.08219949365267865, 0.08192319205190406, 0.08164965809277261, 0.08137884587711594, 0.08111071056538127, 0.08084520834544433, 0.08058229640253803, 0.08032193289024989, 0.08006407690254357, 0.07980868844676221, 0.079555728417573, 0.07930515857181442, 0.07905694150420949, 0.07881104062391006, 0.07856742013183861, 0.07832604499879574, 0.07808688094430304, 0.0778498944161523, 0.07761505257063328, 0.07738232325341368, 0.07715167498104596, 0.07692307692307693, 0.07669649888473704, 0.07647191129018725, 0.07624928516630233, 0.07602859212697055, 0.07580980435789034, 0.07559289460184544, 0.07537783614444091, 0.07516460280028289, 0.07495316889958614, 0.07474350927519359, 0.07453559924999299, 0.07432941462471664, 0.07412493166611012, 0.07392212709545729, 0.07372097807744857, 0.07352146220938077, 0.07332355751067665, 0.07312724241271307, 0.07293249574894728, 0.07273929674533079, 0.07254762501100116, 0.07235746052924216, 0.07216878364870323, 0.07198157507486945, 0.07179581586177382, 0.0716114874039433, 0.07142857142857142, 0.07124704998790965, 0.07106690545187015, 0.07088812050083358, 0.07071067811865475, 0.07053456158585983, 0.07035975447302918, 0.07018624063435965, 0.07001400420140048, 0.06984302957695782, 0.06967330142916177, 0.06950480468569159, 0.06933752452815364, 0.06917144638660747, 0.06900655593423542, 0.06884283908215143, 0.06868028197434452, 0.06851887098275317, 0.06835859270246633, 0.06819943394704735, 0.06804138174397717, 0.06788442333021306, 0.06772854614785964, 0.06757373783994859, 0.06741998624632421, 0.06726727939963124, 0.06711560552140243, 0.06696495301824251, 0.0668153104781061, 0.06666666666666667, 0.06651901052377393, 0.0663723311599972, 0.06622661785325219, 0.06608186004550898, 0.0659380473395787, 0.0657951694959769, 0.06565321642986127, 0.06551217820804184, 0.06537204504606134, 0.06523280730534423, 0.06509445549041194, 0.06495698024616309, 0.06482037235521644, 0.06468462273531508, 0.06454972243679027, 0.06441566264008308, 0.0642824346533225, 0.06415002990995841, 0.06401843996644799, 0.06388765649999399, 0.06375767130633382, 0.06362847629757777, 0.06350006350009525, 0.06337242505244779, 0.06324555320336758, 0.06311944030978031, 0.0629940788348712, 0.06286946134619315, 0.06274558051381586, 0.06262242910851495, 0.0625]

class tree_Node:

    def __init__(self, leader, mask, rank):
        self.leader = leader
        self.mask = mask
        ids = [j for j in tree_NEAR[leader] if j > 0 and (not mask & tree_BITS[j])]
        ids.sort(key=rank.__getitem__, reverse=True)
        self.actions = [[j, 0, 0.0, None, None] for j in ids]
        self.fallback = ids[0] if ids else None
        self.n = 0
        self.pick = None

    def select(self):
        scale = tree_EXPL[self.n]
        self.n += 1
        best = -1e+30
        for edge in self.actions:
            n = edge[1]
            if not n:
                return edge
            score = edge[2] / n + scale * tree_INV[n]
            if score > best:
                best = score
                action = edge
        return action

    def greedy(self):
        if self.pick is None:
            self.pick = max(self.actions, key=lambda e: (e[1], e[2]))
        return self.pick

tree_TRIALS = 256

tree_PAIRS = [[(2, 4), (8, 16), (32, 64)], [(128, 1), (256, 2048), (512, 1024)], [(1, 16777216), (1048576, 8388608), (2097152, 4194304)], [(256, 1048576), (4096, 1), (8192, 16384)], [(2048, 8388608), (1, 524288), (131072, 262144)], [(512, 2097152), (8192, 131072), (32768, 1)], [(1024, 4194304), (16384, 262144), (1, 65536)], [(0, 2), (0, 0), (0, 0)], [(0, 8), (0, 2), (0, 0)], [(0, 32), (0, 0), (0, 2)], [(0, 64), (0, 0), (2, 0)], [(0, 16), (2, 0), (0, 0)], [(0, 0), (0, 8), (0, 0)], [(0, 0), (0, 32), (0, 8)], [(0, 0), (0, 64), (8, 0)], [(0, 0), (0, 0), (0, 32)], [(0, 0), (0, 0), (64, 0)], [(0, 0), (32, 0), (0, 16)], [(0, 0), (64, 0), (16, 0)], [(0, 0), (16, 0), (0, 0)], [(8, 0), (0, 4), (0, 0)], [(32, 0), (0, 0), (0, 4)], [(64, 0), (0, 0), (4, 0)], [(16, 0), (4, 0), (0, 0)], [(4, 0), (0, 0), (0, 0)]]

def tree_remaining(best, mask):
    seen = axes = 0
    for a, b in tree_PAIRS[best]:
        seen += bool(mask & a) + bool(mask & b)
        axes += bool(mask & (a | b))
    return max(3 - axes, 4 - seen)

def tree_trial(root, world, peak, h, rank, force=None):
    node = root
    best = 0
    mask = root.mask
    trace = []
    last = 0
    for step in range(h):
        if not node.actions:
            break
        if force is None:
            edge = node.select()
            trace.append(edge)
        else:
            edge = force if step == 0 else node.greedy()
        last = edge[0]
        mask |= tree_BITS[last]
        if world[last] > world[best]:
            best = last
            branch = 4
        else:
            branch = 3
        if step + 1 == h or not tree_remaining(best, mask):
            break
        child = edge[branch]
        if child is None:
            child = tree_Node(best, mask, rank)
            if force is None:
                edge[branch] = child
        node = child
    cost = mask.bit_count() - root.mask.bit_count() + tree_remaining(best, mask) + int(last != best)
    value = world[best]
    reward = 0.65 * (value == peak) - 0.35 * min(1.0, peak - value) - 0.045 * cost
    if force is not None:
        return (reward, cost)
    for edge in trace:
        edge[1] += 1
        edge[2] += reward

tree_TEST = 96

def tree_search(mask, rank, worlds, peaks, old, h):
    root = tree_Node(0, mask, rank)
    for i in range(tree_TRIALS):
        tree_trial(root, worlds[i], peaks[i], h, rank)
    choice = root.greedy()
    if choice[0] == old:
        return (old, 0.0, 0.0, 0.0)
    ref = next((e for e in root.actions if e[0] == old))
    s = s2 = cost = 0.0
    for i in range(tree_TRIALS, tree_TRIALS + tree_TEST):
        r, c = tree_trial(root, worlds[i], peaks[i], h, rank, choice)
        b, k = tree_trial(root, worlds[i], peaks[i], h, rank, ref)
        delta = r - b
        s += delta
        s2 += delta * delta
        cost += k - c
    return (choice[0], s / tree_TEST, math.sqrt(max(0.0, s2 - s * s / tree_TEST) / (tree_TEST * (tree_TEST - 1))), cost / tree_TEST)

def policy_unc_choices(mu, cov, known, ids, oi, stable, full=False):
    joint = -1
    if any((mu[j] > 0 and j != oi for j in ids)):
        ei, kg = acquisition_scores(mu[:6], cov[:6, :6], ids)

        def winner(scores):
            return ids[max(range(len(ids)), key=lambda i: (round(float(scores[i]), 12), ids[i] == oi, -i))]
        j = winner(ei)
        if winner(kg) == j and j != oi and (mu[j] > 0):
            joint = j
    if joint < 0 and (not stable) and (not full):
        return {}
    mask = 1 + sum((policy_unc_tree_BITS[j + 1] for j in numpy.flatnonzero(known)))
    draws = policy_unc_tree_Z @ numpy.linalg.cholesky(cov).T + mu
    draws[:, known] = -numpy.inf
    worlds = numpy.column_stack([numpy.zeros(len(draws)), draws]).tolist()
    peaks = list(map(max, worlds))
    rank = [0.0, *mu.tolist()]
    two = tree_search(mask, rank, worlds, peaks, oi + 1, 2)
    k = two[0] - 1
    possible = stable and two[1] > 2 * two[2] and (two[3] > 0)
    if not full and (k == oi or (k != joint and (not possible))):
        return {}
    three = tree_search(mask, rank, worlds, peaks, oi + 1, 3)
    result = {}
    if two[0] == three[0] != oi + 1:
        if k == joint:
            result['joint'] = k
        if possible and three[1] > 2 * three[2] and (three[3] > 0):
            result['stable_peak'] = k
    return result

def policy_unc_select_moves(ctrl, a, p, x, j, q, wide):
    if q[2] != 'check' or a.best != p or a.free < 4:
        return {}
    target = a.planned if j == 2 else control_add(a.best, q[1][j - 3])
    old = future_policy_sub(target, p)
    if old not in policy_unc_DIR:
        return {}
    ids = [k for k, d in enumerate(policy_unc_DIR) if control_add(p, d) not in a.seen]
    if len(ids) < 2:
        return {}
    oi = policy_unc_DIR.index(old)
    assert oi in ids
    coords = numpy.asarray(a.io.positions, 'i4')
    vals = numpy.asarray([u[0] for u in a.io.values])
    assert len(coords) == a.used and tuple(coords[vals.argmax()]) == p
    stable_ok = x[1] >= 2 and x[4] >= 2 and (min(x[7:10]) >= 0)
    features = world_encode(coords[None], numpy.array(a.io.values, 'f')[None], numpy.array([len(coords)]))[0]
    m, sd, cal, avg, ens = (t[0] for t in ctrl.bundle.predict(features))
    if not stable_ok and (not any(((m[j] > 0 or avg[j] > 0) and j != oi for j in ids))):
        return {}
    _, C, known = tree_belief(ctrl.theta, coords, vals)
    s = numpy.sqrt(C.diagonal())
    result = {}
    for method, mu, sigma in zip(policy_unc_METHODS, (m, m, avg), (None, cal, ens)):
        cov = C if sigma is None else C * numpy.outer(sigma / s, sigma / s)
        for key, k in policy_unc_choices(mu, cov, known, ids, oi, stable_ok).items():
            result[method + '_' + key] = (control_add(p, policy_unc_DIR[k]), target)
    return result

policy_verify_DIR = ((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1))

def policy_verify_entropy(p):
    return 0.0 if p <= 0 or p >= 1 else -p * math.log(p) - (1 - p) * math.log(1 - p)

def policy_verify_active_choice(a, p, x, j, q, z):
    if q[2] != 'check' or a.best != p or a.free < 3 or (x[4] < 1) or (z[0] > 0.4) or (sum((ch[1] == 'probe' for ch in a.bo)) >= 2):
        return
    old = a.planned if j == 2 else control_add(p, q[1][j - 3])
    if future_policy_sub(old, p) not in policy_verify_DIR:
        return
    ids = [k for k, u in enumerate(policy_verify_DIR) if control_add(p, u) not in a.seen]
    if len(ids) < 2:
        return
    prob = float(z[0])

    def rank(k):
        a, b = (float(z[4 + k]), float(z[10 + k]))
        gain = policy_verify_entropy(a + b) - prob * policy_verify_entropy(a / prob if prob else 0) - (1 - prob) * policy_verify_entropy(b / (1 - prob) if prob < 1 else 0)
        return (int(k ^ 1 in ids), round(gain, 10), int(control_add(p, policy_verify_DIR[k]) == old), -k)
    k = max(ids, key=rank)
    if control_add(p, policy_verify_DIR[k]) != old:
        return ('probe', control_add(p, policy_verify_DIR[k]), old)

def policy_verify_should_stop(z, x):
    return x[4] >= 2 and min(x[7:10]) >= 0 and (z[0] <= 0.05) and (z[3] > 0) and (10 * z[3] > 200 * (z[1] - z[2]))

def policy_verify_proposal(ctrl, a, p, x, j, q, cf, asym):
    votes = {}
    if x[1] >= 2 and x[4] >= 2 and (min(x[7:10]) >= 0):
        t = policy_unc_select_moves(ctrl, a, p, x, j, q, False).get('hybrid_stable_peak')
        if t:
            for k in ('hybrid', 'stack', 'guarded'):
                votes[k] = ('hybrid', *t)
    active = policy_verify_active_choice(a, p, x, j, q, cf)
    if active:
        for k in ('active', 'cf_active', 'asym_active', 'stack', 'guarded'):
            votes[k] = active
    stop = ('stop', p, None)
    if policy_verify_should_stop(cf, x):
        for k in ('cf', 'cf_active'):
            votes[k] = stop
    if policy_verify_should_stop(asym, x):
        for k in ('asym', 'asym_active', 'stack'):
            votes[k] = stop
        if x[4] == 3 and asym[1] + 0.25 * asym[0] <= ctrl.cuts[min(int(x[3]), 5) - 3]:
            votes['guarded'] = stop
    return votes

def policy_verify_evaluate_decisions(ctrl, jobs):
    if not jobs:
        return []
    agent_update([a for a, _, _ in jobs if a.io.reg is None], ctrl.reg, {})
    items = list(stable_stable_choices(jobs, ctrl))
    features_by_id = {}
    for a, g, q, j, entry in items:
        if entry is not None and entry[0] is None:
            p, x = optimum_encode(list(a.io.frames), [optimum_signal(t) for t in a.io.frames.values()])
            features_by_id[a.i] = (p, numpy.asarray(x, 'f4'))
    scores = {}
    if features_by_id:
        scores = dict(zip(features_by_id, ctrl.detector.predict([x for p, x in features_by_id.values()]), strict=True))
    decisions = []
    queries = []
    for a, g, q, j, entry in items:
        j, chosen, info = policy_verify_decide(ctrl, a, q, j, entry, features_by_id.get(a.i), scores.get(a.i))
        if not info:
            decisions.append((a, (j, chosen, {}, None)))
        else:
            p, x = info
            queries.append((a, p, x, j, q))
    if queries:
        xx = numpy.asarray([u[2][:policy_verify_DIM] for u in queries])
        for (a, p, x, j, q), cf, asym in zip(queries, ctrl.cf.predict(xx), ctrl.asym.predict(xx), strict=True):
            votes = explore_propose20(ctrl, a, p, x, j, q, cf, asym)
            state = (a.used, p, *[float(t) for t in cf[:4]], *[float(t) for t in asym[:4]], int(x[4]))
            decisions.append((a, (j, None, votes, state)))
    return decisions

def policy_verify_drive(ctrl, agents, cache):
    for a in agents:
        a.audit = []
    jobs = [(a, a.script(), None) for a in agents]
    while jobs:
        batch = []
        fresh = []
        for a, g, j in jobs:
            try:
                q = joint_policy_advance(a, g, j)
            except (StopIteration, control_Done, gate_StopNow, sem_fastgym.simulator.EpisodeDone):
                continue
            if a.node is None:
                a.node = cache.setdefault(a.i, {})
            node = a.node
            if 'plan' not in node:
                fresh.append((a, g, q))
            else:
                inventory_require(node['prefix'] == tuple(a.io.positions), 'Replayed prefix changed')
            batch.append((a, g, q))
        for a, plan in policy_verify_evaluate_decisions(ctrl, fresh):
            a.node.update(plan=plan, prefix=tuple(a.io.positions), state=dict(a.state, last=a.state.get('last', {}).copy()))
        jobs = []
        for a, g, q in batch:
            node = a.node
            a.state = dict(node['state'], last=node['state']['last'].copy())
            j, chosen, votes, detail = node['plan']
            if detail is not None:
                a.audit.append(detail)
            action = votes.get(a.modes[0])
            dest = action
            a.modes = [k for k in a.modes if votes.get(k) == action]
            if action:
                a.bo.append((a.used, *action))
                if action[0] == 'stop':
                    if a.current != action[1]:
                        a.read(action[1], 'return')
                    a.io.stop()
                    continue
                q[1].append(future_policy_sub(action[1], a.best))
                j = len(q[1]) + 2
            elif chosen:
                kind, target = chosen
                if kind != 'jump':
                    if a.current != target:
                        a.read(target, 'return')
                    a.io.stop()
                    continue
                a.redirects.append((a.used, target))
                q[1].append(future_policy_sub(target, a.best))
                j = len(q[1]) + 2
            a.node = node.setdefault(dest, {})
            jobs.append((a, g, j))

def explore_propose20(ctrl, a, p, x, j, q, cf, asym):
    ordinary = policy_verify_proposal(ctrl, a, p, x, j, q, cf, asym)
    votes = {}
    if 'hybrid' in ordinary:
        for k in ('hybrid20', 'late_stack'):
            votes[k] = ordinary['hybrid']
    if x[4] >= 2 and min(x[7:10]) >= 0:
        if cf[0] <= 0.05 and 'active' in ordinary:
            for k in ('late_active', 'late_stack'):
                votes[k] = ordinary['active']
        for z, names in ((cf, ['cf20']), (asym, ['asym20', 'hybrid20', 'late_stack'])):
            if z[0] <= 0.05 and z[3] > 0 and (10 * z[3] > 20 * (z[1] - z[2])):
                for k in names:
                    votes[k] = ('stop', p, None)
    return votes
Capture = controller_contrast_Capture
Guided = agent_Guided
prepare = policy_bo_prepare
drive = policy_verify_drive
propose20 = explore_propose20
BudgetStop = efficient_BudgetStop
EpisodeDone = sem_fastgym.simulator.EpisodeDone
add = control_add
