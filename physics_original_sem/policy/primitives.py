from math import log

import numpy as np


def require(valid, msg):
    if not valid:
        raise ValueError(msg)


def add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


MASK = np.array([[bool(k & (1 << i)) for i in range(6)] for k in range(64)])
DIR = AXES = ((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1))
RULES = {"need": 0.15, "stop": 0.985, "neighbor": 0.2, "local": 0.85, "reserve": 0.15}


def quality(a, b, g):
    return log(max(a, 1e-8)) + log(max(b, 1e-8)) + 0.25 * log(max(g, 1e-12))


def basic(row):
    a, b, g = map(float, row[:3])
    return quality(a, b, g), log(max(g, 1e-12)), log(max(a, 1e-8)), log(max(b, 1e-8))


def signals1(row):
    return (
        *basic(row),
        *(log(max(1.0e-12, float(t))) for t in row[30:38]),
        float(row[64]),
        float(row[65]),
    )


def signals2(row):
    a = basic(row)
    b = [log(max(1.0e-20, float(row[j]))) for j in (3, 4, 5, 6, 18, 19, 20, 21)]
    c, x, y, h, m = map(float, (row[7], row[64], row[65], row[63], row[62]))
    return (
        *a,
        *b,
        c,
        x,
        y,
        (x * x + y * y) ** 0.5,
        log(max(h, 1.0e-20)),
        m,
        b[0] - a[1],
        b[2] - b[3],
        b[4] - b[5],
        b[4] - b[6],
    )


def signal(raw):
    return signals1(raw), signals2(raw)


def encode(points, values):
    # All geometry is relative. Values and positions are only from the measured prefix.
    n = len(points)
    peak = max(range(n), key=lambda j: values[j][0])
    p = points[peak]
    b = values[peak]
    qs = [v[0] for v in values]
    gs = [v[1] for v in values]
    lookup = dict(zip(points, values))
    adj = [lookup.get(add(p, d)) for d in AXES]
    a = values[0]
    x = [
        n,
        n - 1 - peak,
        b[0] - max(qs[:peak] + qs[peak + 1 :], default=b[0]),
        b[1] - max(gs[:peak] + gs[peak + 1 :], default=b[1]),
        b[0] - a[0],
        b[1] - a[1],
        sum(t is not None for t in adj),
        max(qs) - min(qs),
        max(gs) - min(gs),
        *b,
    ]
    x.extend(u - v for u, v in zip(a, b))
    if n >= 3:
        x.extend(0.5 * (u - v) for u, v in zip(values[1], values[2]))
        x.extend(2 * s - u - v for s, u, v in zip(a, values[1], values[2]))
    else:
        x.extend([0.0] * (2 * len(b)))
    for t in adj:
        x.extend((1, b[0] - t[0], b[1] - t[1], b[2] - t[2], b[3] - t[3]) if t else (0, 0, 0, 0, 0))
    for j in range(n - 1, -1, -1):
        m = points[j]
        v = values[j]
        x.extend(
            (
                m[0] - p[0],
                m[1] - p[1],
                m[2] - p[2],
                v[0] - b[0],
                v[1] - b[1],
                v[-2] - b[-2],
                v[-1] - b[-1],
            )
        )
    x.extend([0.0] * (7 * (20 - n)))
    require(1 <= n <= 20 and len(x) == 235, "Invalid length")
    return p, x


def encode_phase(points, signals):
    # The caller supplies only the prefix. All positions are relative to the first image.
    n = len(points)
    require(3 <= n <= 19 and len(signals) == n, "Length")
    v, z = zip(*signals)
    leader, base_x = encode(points, v)
    j = points.index(leader)
    q = z[j]
    others = [i for i in range(n) if i != j]
    runner = max(others, key=lambda i: z[i][0])
    diff = [a - b for a, b in zip(q, z[runner])]
    gaps = [a - max(b) for a, b in zip(q, zip(*(z[i] for i in others)))]
    lookup = dict(zip(points, z))
    adj = [lookup.get(add(leader, u)) for u in DIR]
    axes = sum(bool(a or b) for a, b in zip(adj[::2], adj[1::2]))
    local = [q[0] - w[0] for w in adj if w]
    paired = [2 * q[0] - a[0] - b[0] for a, b in zip(adj[::2], adj[1::2]) if a and b]
    current = sum(map(abs, sub(points[-1], leader)))
    distance = sum(map(abs, sub(points[runner], leader)))
    agree = int(min(gaps[1:4]) >= 0)
    x = (
        base_x[:9]
        + base_x[21:123]
        + [
            axes,
            len(paired),
            int(j == n - 1),
            current,
            distance,
            agree,
            diff[0] / max(distance, 1),
            min(paired, default=0.0),
            min(local, default=0.0),
            max(local, default=0.0),
        ]
        + diff
        + gaps
        + list(q[12:])
    )
    require(len(x) == 175, "Schema")
    return x, j, agree, axes


def vector(row):
    u, w = signal(row)
    return np.array([*u, *w[4:8]], dtype=float)


def local_key(p, seq):
    return p, sum(1 << j for j, u in enumerate(DIR) if add(p, u) in seq)


def canonical(gaps, codes):
    seen = MASK[codes]
    return np.column_stack([seen, (gaps * seen[:, :, None]).reshape(len(seen), -1)]).astype("f")


def local_input(key, values):
    p, m = key
    return np.stack(
        [values[p] - values[add(p, u)] if m & (1 << i) else np.zeros(18) for i, u in enumerate(DIR)]
    )


def fields_a(seq, b):
    return encode_phase([sub(u, seq[0]) for u in seq], [signal(b[u]) for u in seq])[0]


def winner(seq, values):
    return max(seq, key=lambda u: values[u][0])


def consensus(p, seq, s):
    return all(np.all(s[p][1:4] >= s[t][1:4]) for t in seq)


def best_dir(mask, gain):
    available = [i for i in range(6) if not mask & (1 << i)]
    if not available:
        return None, 0.0
    k = max(available, key=lambda i: gain[i])
    return k, gain[k]


def features(seq, terminal, sc):
    j = len(seq)
    if not 4 <= j <= 18:
        return
    p = winner(seq, sc.s)
    mask = local_key(p, seq)[1]
    n = mask.bit_count()
    if n < 2 or (terminal is not None and terminal != p):
        return
    can_stop = terminal is None and j >= 5 and n >= 3 and seq[-1] != p and consensus(p, seq, sc.s)
    m, plain, _, gain = sc.estimates(p, seq)
    i, risk = best_dir(m, gain)
    probe = risk >= RULES["neighbor"]
    if not (can_stop or probe):
        return
    second = sorted([gain[k] for k in range(6) if not m & (1 << k)] + [0.0, 0.0], reverse=True)[1]
    local = local_input((p, m), sc.s)
    drop = float(np.median(local[MASK[m], 0]))
    x = np.array(
        [
            *fields_a(seq, sc.b),
            plain,
            risk,
            second,
            risk - second,
            drop,
            6 - n,
            *[int(k == i) for k in range(6)],
        ],
        dtype="f",
    )
    z = canonical(local[None], [m])[0]
    meta = [
        j,
        int(terminal is not None),
        seq.index(p),
        i if i is not None else -1,
        int(can_stop),
        int(can_stop and plain >= RULES["local"]),
        int(probe),
        int(p == seq[-1]),
    ]
    return x, z, meta
