"""Robustness: is the trailing-favorite underpricing real, or a liquidity artifact?"""
import numpy as np, pandas as pd, sys
rng = np.random.default_rng(23)

def load(p, s):
    d = pd.read_csv(p); d["sport"] = s
    d = d.dropna(subset=["pre_home_price","k_bid","k_ask","home_score","away_score","period"])
    d = d[(d.k_bid > 0) & (d.k_ask < 1) & (d.k_ask >= d.k_bid)]
    d["gid"] = s + "|" + d.event.astype(str)
    fh = d.pre_home_price > 0.5
    d["fav_home"] = fh
    d["pre_fav"] = np.where(fh, d.pre_home_price, 1 - d.pre_home_price)
    hm = (d.k_bid + d.k_ask) / 2
    d["fav_mid"] = np.where(fh, hm, 1 - hm)
    d["fav_ask"] = np.where(fh, d.k_ask, 1 - d.k_bid)
    d["dog_ask"] = np.where(fh, 1 - d.k_bid, d.k_ask)
    d["spread"] = (d.k_ask - d.k_bid)
    d["fav_marg"] = np.where(fh, d.home_score - d.away_score, d.away_score - d.home_score)
    d["fav_won"] = np.where(fh, d.home_won, 1 - d.home_won)
    d["dog_won"] = 1 - d.fav_won
    return d
d = pd.concat([load(a.split(":")[0], a.split(":")[1]) for a in sys.argv[1:]], ignore_index=True)
# per-game median spread = liquidity proxy
d["gspread"] = d.groupby("gid")["spread"].transform("median")
def fee(p): return 0.07 * p * (1 - p)

def gap_ci(s, n=3000):
    g = s.groupby("gid", observed=True).agg(sm=("fav_mid","sum"), sw=("fav_won","sum"), nn=("fav_mid","size"))
    sm, sw, nn = g.sm.to_numpy(), g.sw.to_numpy(), g.nn.to_numpy()
    G = len(nn); k = rng.integers(0, G, size=(n, G))
    v = (sm[k]-sw[k]).sum(1)/nn[k].sum(1)*100
    return (s.fav_mid.mean()-s.fav_won.mean())*100, np.percentile(v,[2.5,97.5])

print("="*98)
print("ROBUSTNESS CHECKS")
print("="*98)

print("\n[A] LIQUIDITY SPLIT — pregame fav >=0.75 and trailing")
print("    if the effect only exists in wide-spread games, it is an illiquidity artifact")
print(f"  {'liquidity':>26} {'n':>6} {'games':>6} {'medspr(c)':>10} {'priced':>7} {'realized':>9} {'gap(pp)':>8} {'95% CI':>18}")
base = d[(d.pre_fav >= .75) & (d.fav_marg < 0)]
for nm, s in [("tight books (<=1c)", base[base.gspread <= .01]),
              ("medium (2-3c)",      base[(base.gspread > .01) & (base.gspread <= .03)]),
              ("wide (>3c)",         base[base.gspread > .03])]:
    if s.gid.nunique() < 8: print(f"  {nm:>26} too few games ({s.gid.nunique()})"); continue
    g, (lo, hi) = gap_ci(s)
    print(f"  {nm:>26} {len(s):>6} {s.gid.nunique():>6} {s.gspread.median()*100:>10.1f} "
          f"{s.fav_mid.mean():>7.3f} {s.fav_won.mean():>9.3f} {g:>+8.1f} {f'[{lo:+.1f},{hi:+.1f}]':>18}")

print("\n[B] THE EXACT SCENARIO YOU DESCRIBED — heavy favorite trailing by a field goal or less")
print(f"  {'pregame fav':>14} {'margin':>9} {'n':>6} {'games':>6} {'priced':>7} {'realized':>9} {'gap(pp)':>8} {'95% CI':>18}")
for thr, nm in [(.70, ">=70c"), (.80, ">=80c")]:
    for lo_, hi_, mn in [(-3, -1, "down 1-3"), (-7, -4, "down 4-7"), (-14, -8, "down 8-14")]:
        s = d[(d.pre_fav >= thr) & (d.fav_marg >= lo_) & (d.fav_marg <= hi_)]
        if s.gid.nunique() < 8: continue
        g, (l, h) = gap_ci(s)
        print(f"  {nm:>14} {mn:>9} {len(s):>6} {s.gid.nunique():>6} {s.fav_mid.mean():>7.3f} "
              f"{s.fav_won.mean():>9.3f} {g:>+8.1f} {f'[{l:+.1f},{h:+.1f}]':>18}")

print("\n[C] CAN THE CORRECT SIDE BE TRADED? buy the TRAILING FAVORITE at the offer")
print(f"  {'entry rule':>40} {'bets':>5} {'cost':>6} {'win%':>6} {'ROI%':>8} {'95% CI':>20}")
def bt(sub, label, side="fav", liq=None):
    if liq is not None: sub = sub[sub.gspread <= liq]
    if sub.gid.nunique() < 8: return
    f0 = sub.sort_values("ts").groupby("gid").first()
    px = (f0.fav_ask if side == "fav" else f0.dog_ask).to_numpy()
    wn = (f0.fav_won if side == "fav" else f0.dog_won).to_numpy()
    cost = px + fee(px); pnl = np.where(wn == 1, 1 - cost, -cost)
    n = len(cost); roi = pnl.sum()/cost.sum()*100
    k = rng.integers(0, n, size=(4000, n))
    bs = pnl[k].sum(1)/cost[k].sum(1)*100
    lo, hi = np.percentile(bs, [2.5, 97.5])
    print(f"  {label:>40} {n:>5} {cost.mean():>6.3f} {wn.mean()*100:>6.1f} {roi:>+8.2f} "
          f"{f'[{lo:+.1f}, {hi:+.1f}]':>20}")
for thr in (.70, .80):
    bt(d[(d.pre_fav >= thr) & (d.fav_marg < 0)], f"fav>={thr:.2f}, first minute trailing")
    bt(d[(d.pre_fav >= thr) & (d.fav_marg <= -4)], f"fav>={thr:.2f}, first trailing by 4+")
    bt(d[(d.pre_fav >= thr) & (d.fav_marg < 0) & (d.period >= 3)],
       f"fav>={thr:.2f}, trailing in 2nd half")
print("    restricted to liquid books (game median spread <=2c):")
for thr in (.70, .80):
    bt(d[(d.pre_fav >= thr) & (d.fav_marg < 0)], f"fav>={thr:.2f}, trailing [liquid]", liq=.02)

print("\n[D] SANITY — does the bias also show up BEFORE any score (fav leading or tied)?")
print(f"  {'state':>26} {'n':>6} {'games':>6} {'priced':>7} {'realized':>9} {'gap(pp)':>8} {'95% CI':>18}")
for nm, s in [("fav>=0.75, leading", d[(d.pre_fav>=.75)&(d.fav_marg>0)]),
              ("fav>=0.75, tied",    d[(d.pre_fav>=.75)&(d.fav_marg==0)]),
              ("fav>=0.75, trailing",d[(d.pre_fav>=.75)&(d.fav_marg<0)])]:
    if s.gid.nunique() < 8: continue
    g,(l,h) = gap_ci(s)
    print(f"  {nm:>26} {len(s):>6} {s.gid.nunique():>6} {s.fav_mid.mean():>7.3f} "
          f"{s.fav_won.mean():>9.3f} {g:>+8.1f} {f'[{l:+.1f},{h:+.1f}]':>18}")

print("\n[E] HOW OFTEN IS THE PREMISE TRUE? heavy favorite trails at some point")
for thr in (.70,.80,.85):
    sub = d[d.pre_fav>=thr]
    tot = sub.gid.nunique()
    trail = sub[sub.fav_marg<0].gid.nunique()
    won_after = sub[sub.fav_marg<0].groupby("gid").fav_won.first().mean() if trail else float("nan")
    print(f"  pregame fav>={thr:.2f}: {tot} games, trailed at some point in {trail} "
          f"({trail/tot*100:.0f}%), of those the favorite still won {won_after*100:.0f}%")
