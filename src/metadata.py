"""Encode review metadata for candidate selection and final score calibration."""
import itertools
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from threadpoolctl import threadpool_limits
from .common import _read_json, log, SEED, zrow

POOL_SIZE = 100


def features(rows, reviews):
    """Extract days since the Unix epoch, log votes, rating, verification and log review length."""
    def col(key):
        return np.array([[float(r[key]) for r in q["reviews"]] for q in rows])
    # JSON booleans map to 0/1. Reject ambiguous values such as the string "False".
    verified = np.asarray([[r["verified_purchase"] for r in q["reviews"]] for q in rows])
    if verified.dtype != np.bool_:
        raise ValueError("Expected JSON booleans for verified_purchase")
    length = np.log1p([[len(text) for text in group] for group in reviews])
    x = np.stack((col("timestamp") / 86400000, np.log1p(col("helpful_vote")),
                  col("rating"), verified.astype(float), length), -1)
    if x.shape != (len(rows), 5, 5) or not np.isfinite(x).all():
        raise ValueError("Expected five reviews with finite metadata per query")
    return x


class Encoder(nn.Module):
    """Apply one residual GCN layer to a complete review graph with self-loops."""
    def __init__(self):
        super().__init__()
        # Initialize the length column at zero without changing the other random draws.
        with torch.random.fork_rng(devices=[]):
            first = nn.Linear(5, 32)
        with torch.no_grad():
            first.weight[:, :-1].uniform_(-0.5, 0.5)
            first.weight[:, -1].zero_()
            first.bias.uniform_(-0.5, 0.5)
        self.phi = nn.Sequential(first, nn.ReLU(), nn.Linear(32, 32), nn.ReLU())
        self.rho = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 32))

        # Keep the random sequence for training splits independent of graph layer initialization.
        with torch.random.fork_rng(devices=[]):
            self.proj = nn.Linear(32, 32, bias=False)

    def forward(self, x):
        h = self.phi(x)
        # Every node has degree m, so normalized aggregation is the mean over all m reviews.
        h = h + self.proj(h).mean(dim=1, keepdim=True)
        pooled = torch.cat([h.mean(1), h.amax(1)], dim=1)
        return F.normalize(self.rho(pooled), dim=-1)


def load_encoder(path):
    """Load a compatible metadata encoder without modifying existing checkpoints."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if "proj.weight" not in state:
        raise ValueError(f"{path} lacks GCN weights. Use a matching checkpoint or train in a fresh directory.")
    net = Encoder()
    net.load_state_dict(state)
    return net.eval()


def train(data, seed):
    """Train with symmetric InfoNCE on disjoint sets of three and two reviews per product."""
    torch.manual_seed(seed)
    net = Encoder()
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.01)
    epochs = 30
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0001)
    log("encoder seed", seed, "params", sum(x.numel() for x in net.parameters()))
    for ep in range(1, epochs + 1):
        # Each product supplies two disjoint views. Other products are in-batch negatives.
        perm = torch.rand(len(data), 5).argsort(1)
        x = data[torch.arange(len(data))[:, None], perm]
        total = 0.0
        for ids in torch.randperm(len(data)).split(256):
            q = net(x[ids, :3])
            p = net(x[ids, 3:])
            logits = (q @ p.T) / 0.07
            target = torch.arange(len(ids))
            loss = 0.5 * (
                F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            total += loss.item() * len(ids)
        sched.step()
        if ep in (1, 10, 20, 30):
            log("epoch", ep, "train loss", round(total / len(data), 5))
    return net.eval()


@torch.enable_grad()
def fit(x, f, y, prior=0.4):
    """Fit listwise score weights with an L2 penalty. The prior determines the weight
    of examples where the correct product has a review profile."""
    # A listwise target exists only if the shortlist contains the gold product.
    ok = y.any(1)
    if not ok.any() or not 0 <= prior <= 1 or not (y[ok].sum(1) == 1).all():
        raise ValueError("Calibration requires a valid prior and single-gold shortlists")
    data = np.concatenate((x[ok, :, None], f[ok]), axis=-1)
    # Simulate a missing gold profile without changing any competing product.
    absent = data.copy()
    absent[:, :, 1:] *= (~y[ok])[:, :, None]
    inputs = torch.tensor(np.concatenate([data, absent]), dtype=torch.float64)
    target = torch.tensor(y[ok].argmax(1), dtype=torch.long).repeat(2)
    weights = inputs.new_tensor([prior, 1 - prior]).repeat_interleave(int(ok.sum()))

    coef = nn.Parameter(inputs.new_zeros(inputs.shape[-1]))
    optimizer = torch.optim.Adam([coef], lr=0.1)
    for _ in range(1000):
        optimizer.zero_grad(set_to_none=True)
        losses = F.cross_entropy(inputs @ coef, target, reduction="none")
        # Apply the L2 penalty once per weighted sum of query losses.
        loss = weights @ losses + 0.5 * coef.square().sum()
        loss.backward()
        if coef.grad.abs().max().item() < 1e-5:
            break
        optimizer.step()
    else:
        raise RuntimeError("Adam calibration did not converge")
    a = coef.detach().numpy()
    if not np.isfinite(a).all() or a[0] <= 0:
        raise ValueError("Expected a positive hybrid coefficient")
    # Positive rescaling preserves the ranking and makes the hybrid coefficient one.
    return a[1:] / a[0]


def profile_index(d):
    """Map products to labeled review groups. Use -1 when no profile exists."""
    idx = np.full(len(d["item_ids"]), -1)
    idx[d["tr_gold"]] = np.arange(len(d["tr_gold"]))
    if (idx >= 0).sum() != len(d["tr_gold"]):
        raise ValueError("Expected unique train products")
    return idx


def similarity(q, p, idx):
    out = np.zeros(idx.shape)
    rows, cols = np.nonzero(idx >= 0)
    for start in range(0, len(rows), 16384):
        r, c = rows[start:start+16384], cols[start:start+16384]
        out[r, c] = (q[r] * p[idx[r, c]]).sum(-1).numpy()
    return out


def load_config(ckpt):
    """Reject calibration weights fitted on a different score or candidate pool."""
    config = json.loads((ckpt / "config.json").read_text(encoding="utf8"))
    if config.get("encoder") != "gcn1_relu":
        raise ValueError(f"Expected a one-layer GCN metadata checkpoint at {ckpt}")
    if config.get("calibration") != "hybrid" or config.get("pool_size") != POOL_SIZE:
        raise ValueError(f"Expected hybrid top-{POOL_SIZE} calibration. Move {ckpt} aside and run the meta stage.")
    if len(config["mean"]) != 5 or len(config["std"]) != 5:
        raise ValueError("Expected a five-feature metadata checkpoint with review length")
    return config


def train_metadata(d, ckpt, cands, hybrid, *, encoder_path=None):
    """Fit the metadata adjustment against the standardized hybrid pool before reranking."""
    if cands.shape != hybrid.shape or cands.shape != (len(d["val"]), POOL_SIZE):
        raise ValueError("Expected the complete hybrid validation pool")
    if (ckpt / "config.json").exists():
        load_config(ckpt)
        load_encoder(ckpt / "encoder.pt")
        log(f"Reusing metadata checkpoint at {ckpt}. Skipping encoder training and calibration.")
        return
    with threadpool_limits(1):
        v = d["val"]
        idx = profile_index(d)[cands]
        y = idx == v[:, None]
        raw = features(_read_json("train_gold.json"), d["tr_rev"])
        fit_rows = raw[d["fit"]]
        mu, sd = fit_rows.mean((0, 1)), fit_rows.std((0, 1))
        data = torch.tensor((raw - mu) / sd, dtype=torch.float32)
        if encoder_path is None:
            net = train(data[d["fit"]], SEED)
        else:
            net = load_encoder(encoder_path)
        scores = zrow(hybrid)
        weights = []
        # Average calibration weights over ten random splits of five reviews into groups of three and two.
        with torch.no_grad():
            for seed in range(100, 110):
                perm = np.random.default_rng(seed).random(raw.shape[:2]).argsort(1)
                x = data[torch.arange(len(data))[:, None], torch.as_tensor(perm)]
                sim = similarity(net(x[v, :3]), net(x[:, 3:]), idx)
                weights.append(fit(scores, np.dstack((idx >= 0, sim)), y))
        ckpt.mkdir(parents=True, exist_ok=True)
        torch.save(net.state_dict(), ckpt / "encoder.pt")
        config = dict(encoder="gcn1_relu", mean=mu.tolist(), std=sd.tolist(), weights=np.mean(weights, 0).tolist(),
                      calibration="hybrid", pool_size=POOL_SIZE, calibration_optimizer="Adam")
        (ckpt / "config.json").write_text(json.dumps(config, indent=2), encoding="utf8")
        log("metadata calibration", config["weights"])


@torch.inference_mode()
def metadata_delta(d, ckpt, cands):
    """Average cosine similarity over 100 pairs of review subsets.
    Each pair contains three test reviews and two labeled reviews for the candidate."""
    config = load_config(ckpt)
    net = load_encoder(ckpt / "encoder.pt")

    def embed(name, count, reviews):
        raw = features(_read_json(name), reviews)
        x = torch.tensor((raw - config["mean"]) / config["std"], dtype=torch.float32)
        # Leave both means unnormalized so their dot product averages all 100 subset cosines.
        return torch.stack([net(x[:, s, :]) for s in itertools.combinations(range(5), count)]).mean(0)

    with threadpool_limits(1):
        q = embed("test_queries.json", 3, d["te_rev"])
        p = embed("train_gold.json", 2, d["tr_rev"])
        idx = profile_index(d)[cands]
        bias, scale = config["weights"]
        # Products without a training profile receive no adjustment during selection or final ranking.
        return bias * (idx >= 0) + scale * similarity(q, p, idx)


def select_candidates(d, ckpt, cands, hybrid, k):
    """Rank the full hybrid pool on the same scale used for calibration."""
    if cands.shape != hybrid.shape or cands.shape[1] != POOL_SIZE or not 0 < k <= POOL_SIZE:
        raise ValueError("Invalid hybrid pool or shortlist size")
    delta = metadata_delta(d, ckpt, cands)
    order = (-(zrow(hybrid) + delta)).argsort(1, kind="stable")[:, :k]
    # Retain raw hybrid scores so final fusion adds the metadata term only once.
    return tuple(np.take_along_axis(x, order, axis=1) for x in (cands, hybrid, delta))
