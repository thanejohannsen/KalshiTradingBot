"""Rigorous test: are trailing favorites overpriced in Kalshi live football markets?"""
import numpy as np, pandas as pd, sys
rng = np.random.default_rng(11)
pd.set_option("display.width", 200)

def load(path, sport):
    d = pd.read_csv(path)
    d["sport"] = sport
    d = d.dropna(subset=["pre_home_price","k_last","k_bid","k_ask",
                         "home_score","away_score","period"])
    d = d[(d.k_bid > 0) & (d.k_ask < 1) & (d.k_ask >= d.k_bid)]
    d["gid"] = sport + "|" + d.event.astype(str)
    d["fav_home"] = d.pre_home_price > 0.5
    d["pre_fav"]  = np.where(d.fav_home, d.pre_home_price, 1 - d.pre_home_price)
    d["home_mid"] = (d.k_bid + d.k_ask) / 2
    d["fav_mid"]  = np.where(d.fav_home, d.home_mid, 1 - d.home_mid)
    d["dog_ask"]  = np.where(d.fav_home, 1 - d.k_bid, d.k_ask)   # buy dog = buy NO on home
    d["fav_ask"]  = np.where(d.fav_home, d.k_ask, 1 - d.k_bid)
    d["fav_marg"] = np.where(d.fav_home, d.home_score - d.away_score,
                                         d.away_score - d.home_score)
    d["fav_won"]  = np.where(d.fav_home, d.home_won, 1 - d.home_won)
    d["dog_won"]  = 1 - d.fav_won
    d["espn_fav"] = np.where(d.fav_home, d.espn_home_wp, 1 - d.espn_home_wp)
    return d

frames = []
for arg in sys.argv[1:]:
    p, s = arg.split(":")
    frames.append(load(p, s))
d = pd.concat(frames, ignore_index=True)

def fee(p): return 0.07 * p * (1 - p)

def clust_ci(df, fn, n=2000):
    """Cluster bootstrap by game of mean(fav_mid)-mean(fav_won), in percentage points."""
    g = df.groupby("gid", observed=True).agg(
        sm=("fav_mid", "sum"), sw=("fav_won", "sum"), nn=("fav_mid", "size"))
    sm = g.sm.to_numpy(); sw = g.sw.to_numpy(); nn = g.nn.to_numpy()
    G = len(nn)
    k = rng.integers(0, G, size=(n, G))
    num = (sm[k] - sw[k]).sum(axis=1)
    den = nn[k].sum(axis=1)
    return np.percentile(num / den * 100, [2.5, 97.5])

gap_fn = lambda s: (s.fav_mid.mean() - s.fav_won.mean()) * 100

print("="*96)
print("KALSHI LIVE FOOTBALL — IS THE TRAILING FAVORITE OVERPRICED?")
print("="*96)
for s, g in d.groupby("sport"):
    print(f"{s}: {g.gid.nunique()} games, {len(g)} in-game observations, "
          f"{g.date.min()} .. {g.date.max()}")
print(f"POOLED: {d.gid.nunique()} games, {len(d)} observations")

# -------- 1. calibration with clustered CIs --------
print("\n[1] CALIBRATION OF THE LIVE PRICE  (gap>0 = priced too HIGH)")
print(f"  {'price':>12} {'n':>6} {'games':>6} {'priced':>7} {'realized':>9} {'gap(pp)':>8} {'95% CI':>18}")
d["pb"] = pd.cut(d.fav_mid, [0,.1,.2,.3,.4,.5,.6,.7,.8,.9,1.0])
for b, s in d.groupby("pb", observed=True):
    if len(s) < 100: continue
    lo, hi = clust_ci(s, gap_fn, 1200)
    print(f"  {str(b):>12} {len(s):>6} {s.gid.nunique():>6} {s.fav_mid.mean():>7.3f} "
          f"{s.fav_won.mean():>9.3f} {gap_fn(s):>+8.1f} {f'[{lo:+.1f},{hi:+.1f}]':>18}")

# -------- 2. focal test --------
print("\n[2] FOCAL TEST — pregame favorite currently TRAILING")
print(f"  {'sport':>7} {'pregame fav':>12} {'n':>6} {'games':>6} {'priced':>7} {'realized':>9} {'gap(pp)':>8} {'95% CI':>18}")
for sport in list(d.sport.unique()) + ["POOLED"]:
    sub0 = d if sport == "POOLED" else d[d.sport == sport]
    for thr, nm in [(0.65, ">=65c"), (0.75, ">=75c"), (0.85, ">=85c")]:
        s = sub0[(sub0.pre_fav >= thr) & (sub0.fav_marg < 0)]
        if s.gid.nunique() < 5: continue
        lo, hi = clust_ci(s, gap_fn, 1200)
        print(f"  {sport:>7} {nm:>12} {len(s):>6} {s.gid.nunique():>6} {s.fav_mid.mean():>7.3f} "
              f"{s.fav_won.mean():>9.3f} {gap_fn(s):>+8.1f} {f'[{lo:+.1f},{hi:+.1f}]':>18}")

# -------- 3. strategy backtest --------
print("\n[3] STRATEGY — buy the leading underdog at the offer, hold to settlement")
print("    one bet per game, entered the first minute the favorite trails; fees included")
print(f"  {'rule':>34} {'bets':>5} {'cost':>6} {'win%':>6} {'ROI%':>8} {'95% CI (ROI%)':>20}")
def bt(sub, label, side="dog"):
    if sub.gid.nunique() < 5: return
    f0 = sub.sort_values("ts").groupby("gid").first()
    px = f0.dog_ask if side == "dog" else f0.fav_ask
    wn = f0.dog_won if side == "dog" else f0.fav_won
    cost = (px + fee(px)).to_numpy(); win = wn.to_numpy()
    pnl = np.where(win == 1, 1 - cost, -cost)
    n = len(cost); roi = pnl.sum() / cost.sum() * 100
    bs = np.empty(3000)
    for i in range(3000):
        k = rng.integers(0, n, n); bs[i] = pnl[k].sum() / cost[k].sum() * 100
    lo, hi = np.percentile(bs, [2.5, 97.5])
    print(f"  {label:>34} {n:>5} {cost.mean():>6.3f} {win.mean()*100:>6.1f} {roi:>+8.2f} "
          f"{f'[{lo:+.1f}, {hi:+.1f}]':>20}")
for sport in list(d.sport.unique()) + ["POOLED"]:
    s0 = d if sport == "POOLED" else d[d.sport == sport]
    for thr in (0.65, 0.75, 0.85):
        bt(s0[(s0.pre_fav >= thr) & (s0.fav_marg < 0)], f"{sport} dog | pre-fav>={thr:.2f}")
print("\n    control — buy the TRAILING FAVORITE instead:")
for sport in list(d.sport.unique()) + ["POOLED"]:
    s0 = d if sport == "POOLED" else d[d.sport == sport]
    for thr in (0.75,):
        bt(s0[(s0.pre_fav >= thr) & (s0.fav_marg < 0)], f"{sport} FAV | pre-fav>={thr:.2f}", "fav")

# -------- 4. vs ESPN model --------
e = d.dropna(subset=["espn_fav"])
print(f"\n[4] KALSHI vs ESPN WIN-PROBABILITY MODEL  (n={len(e)})")
print(f"  {'state':>28} {'n':>6} {'kalshi':>7} {'espn':>7} {'realized':>9} {'K-ESPN':>8}")
rows = [("all in-game minutes", e),
        ("pre-fav>=0.65 & trailing", e[(e.pre_fav >= .65) & (e.fav_marg < 0)]),
        ("pre-fav>=0.75 & trailing", e[(e.pre_fav >= .75) & (e.fav_marg < 0)]),
        ("pre-fav>=0.75 & trail 1-3", e[(e.pre_fav >= .75) & (e.fav_marg < 0) & (e.fav_marg >= -3)])]
for nm, s in rows:
    if len(s) < 50: continue
    print(f"  {nm:>28} {len(s):>6} {s.fav_mid.mean():>7.3f} {s.espn_fav.mean():>7.3f} "
          f"{s.fav_won.mean():>9.3f} {(s.fav_mid.mean()-s.espn_fav.mean())*100:>+8.1f}")
bk = ((e.fav_mid - e.fav_won)**2).mean(); be = ((e.espn_fav - e.fav_won)**2).mean()
print(f"  Brier score: kalshi={bk:.4f}  espn={be:.4f}   (lower is better)")

# -------- 5. cost of trading --------
print("\n[5] TRANSACTION COST (what any edge must clear)")
print(f"  {'price':>7} {'spread(c)':>10} {'fee(c)':>8} {'total hurdle(pp)':>18}")
for lo_, hi_ in [(.05,.15),(.15,.25),(.25,.35),(.35,.45),(.45,.55),(.55,.70),(.70,.90)]:
    s = d[(d.dog_ask >= lo_) & (d.dog_ask < hi_)]
    if len(s) < 100: continue
    sp = ((s.k_ask - s.k_bid) * 100).mean(); fe = (fee(s.dog_ask) * 100).mean()
    print(f"  {(lo_+hi_)/2:>7.2f} {sp:>10.2f} {fe:>8.2f} {sp/2 + fe:>18.2f}")
