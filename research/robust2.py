"""Fixed liquidity split + direct test of the overreaction trade."""
import numpy as np, pandas as pd, sys
rng = np.random.default_rng(31)
def load(p,s):
    d=pd.read_csv(p); d["sport"]=s
    d=d.dropna(subset=["pre_home_price","k_bid","k_ask","home_score","away_score","period"])
    d=d[(d.k_bid>0)&(d.k_ask<1)&(d.k_ask>=d.k_bid)]
    d["gid"]=s+"|"+d.event.astype(str)
    fh=d.pre_home_price>0.5; d["fav_home"]=fh
    d["pre_fav"]=np.where(fh,d.pre_home_price,1-d.pre_home_price)
    hm=(d.k_bid+d.k_ask)/2
    d["fav_mid"]=np.where(fh,hm,1-hm)
    d["fav_ask"]=np.where(fh,d.k_ask,1-d.k_bid)
    d["dog_ask"]=np.where(fh,1-d.k_bid,d.k_ask)
    d["spr_c"]=np.round((d.k_ask-d.k_bid)*100).astype(int)
    d["fav_marg"]=np.where(fh,d.home_score-d.away_score,d.away_score-d.home_score)
    d["fav_won"]=np.where(fh,d.home_won,1-d.home_won)
    d["dog_won"]=1-d.fav_won
    d["drop"]=d.pre_fav-d.fav_mid            # how far the favorite has fallen
    return d
d=pd.concat([load(a.split(":")[0],a.split(":")[1]) for a in sys.argv[1:]],ignore_index=True)
d["gspr"]=d.groupby("gid")["spr_c"].transform("median")
def fee(p): return 0.07*p*(1-p)
def gap_ci(s,n=3000):
    g=s.groupby("gid",observed=True).agg(sm=("fav_mid","sum"),sw=("fav_won","sum"),nn=("fav_mid","size"))
    sm,sw,nn=g.sm.to_numpy(),g.sw.to_numpy(),g.nn.to_numpy()
    k=rng.integers(0,len(nn),size=(n,len(nn)))
    return (s.fav_mid.mean()-s.fav_won.mean())*100, np.percentile((sm[k]-sw[k]).sum(1)/nn[k].sum(1)*100,[2.5,97.5])

print("[A-FIXED] LIQUIDITY SPLIT — pregame fav >=0.75, trailing (spread in whole cents)")
print(f"  {'game median spread':>22} {'n':>6} {'games':>6} {'priced':>7} {'realized':>9} {'gap(pp)':>8} {'95% CI':>18}")
base=d[(d.pre_fav>=.75)&(d.fav_marg<0)]
for nm,s in [("1 cent",base[base.gspr<=1]),("2 cents",base[base.gspr==2]),
             ("3-4 cents",base[(base.gspr>=3)&(base.gspr<=4)]),("5+ cents",base[base.gspr>=5])]:
    if s.gid.nunique()<8: print(f"  {nm:>22} only {s.gid.nunique()} games"); continue
    g,(lo,hi)=gap_ci(s)
    print(f"  {nm:>22} {len(s):>6} {s.gid.nunique():>6} {s.fav_mid.mean():>7.3f} {s.fav_won.mean():>9.3f} "
          f"{g:>+8.1f} {f'[{lo:+.1f},{hi:+.1f}]':>18}")
print("\n  spread distribution across all football game-minutes:")
print("   ", d.spr_c.value_counts().sort_index().head(8).to_dict())

print("\n[F] THE OVERREACTION TRADE — buy the favorite after its price has COLLAPSED")
print("    'drop' = pregame favorite price minus current price")
print(f"  {'rule':>42} {'bets':>5} {'cost':>6} {'win%':>6} {'ROI%':>8} {'95% CI':>20}")
def bt(sub,label,side="fav"):
    if sub.gid.nunique()<10: return
    f0=sub.sort_values("ts").groupby("gid").first()
    px=(f0.fav_ask if side=="fav" else f0.dog_ask).to_numpy()
    wn=(f0.fav_won if side=="fav" else f0.dog_won).to_numpy()
    px=np.clip(px,0.01,0.99)
    cost=px+fee(px); pnl=np.where(wn==1,1-cost,-cost)
    n=len(cost); roi=pnl.sum()/cost.sum()*100
    k=rng.integers(0,n,size=(4000,n))
    lo,hi=np.percentile(pnl[k].sum(1)/cost[k].sum(1)*100,[2.5,97.5])
    print(f"  {label:>42} {n:>5} {cost.mean():>6.3f} {wn.mean()*100:>6.1f} {roi:>+8.2f} "
          f"{f'[{lo:+.1f}, {hi:+.1f}]':>20}")
for dr in (.15,.25,.35):
    bt(d[(d.pre_fav>=.70)&(d["drop"]>=dr)], f"fav>=0.70, price dropped >={dr*100:.0f}c")
for dr in (.15,.25,.35):
    bt(d[(d.pre_fav>=.80)&(d["drop"]>=dr)], f"fav>=0.80, price dropped >={dr*100:.0f}c")
bt(d[(d.pre_fav>=.80)&(d["drop"]>=.25)&(d.period<=2)], "fav>=0.80, dropped >=25c, 1st half")
bt(d[(d.pre_fav>=.80)&(d["drop"]>=.25)&(d.gspr<=2)],   "fav>=0.80, dropped >=25c, liquid books")
print("    mirror — buy the DOG in the same spots (what you proposed):")
for dr in (.25,.35):
    bt(d[(d.pre_fav>=.80)&(d["drop"]>=dr)], f"DOG when fav>=0.80 dropped >={dr*100:.0f}c","dog")

print("\n[G] CALIBRATION BY SIZE OF THE PRICE DROP (pregame fav >=0.70)")
print(f"  {'drop':>14} {'n':>6} {'games':>6} {'priced':>7} {'realized':>9} {'gap(pp)':>8} {'95% CI':>18}")
s0=d[d.pre_fav>=.70].copy()
s0["db"]=pd.cut(s0["drop"],[-1,0,.1,.2,.3,.45,1.0],
                labels=["<=0 (no drop)","0-10c","10-20c","20-30c","30-45c","45c+"])
for b,s in s0.groupby("db",observed=True):
    if s.gid.nunique()<10: continue
    g,(lo,hi)=gap_ci(s)
    print(f"  {str(b):>14} {len(s):>6} {s.gid.nunique():>6} {s.fav_mid.mean():>7.3f} {s.fav_won.mean():>9.3f} "
          f"{g:>+8.1f} {f'[{lo:+.1f},{hi:+.1f}]':>18}")
