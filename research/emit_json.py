import numpy as np, pandas as pd, json, sys
rng=np.random.default_rng(31)
def load(p,s):
    d=pd.read_csv(p); d["sport"]=s
    d=d.dropna(subset=["pre_home_price","k_bid","k_ask","home_score","away_score","period"])
    d=d[(d.k_bid>0)&(d.k_ask<1)&(d.k_ask>=d.k_bid)]
    d["gid"]=s+"|"+d.event.astype(str)
    fh=d.pre_home_price>0.5
    d["pre_fav"]=np.where(fh,d.pre_home_price,1-d.pre_home_price)
    hm=(d.k_bid+d.k_ask)/2
    d["fav_mid"]=np.where(fh,hm,1-hm)
    d["fav_ask"]=np.where(fh,d.k_ask,1-d.k_bid)
    d["dog_ask"]=np.where(fh,1-d.k_bid,d.k_ask)
    d["spr_c"]=np.round((d.k_ask-d.k_bid)*100).astype(int)
    d["fav_marg"]=np.where(fh,d.home_score-d.away_score,d.away_score-d.home_score)
    d["fav_won"]=np.where(fh,d.home_won,1-d.home_won)
    d["dog_won"]=1-d.fav_won
    d["drop"]=d.pre_fav-d.fav_mid
    return d
d=pd.concat([load("nfl_live_odds.csv","NFL"),load("cfb_live_odds.csv","CFB")],ignore_index=True)
d["gspr"]=d.groupby("gid")["spr_c"].transform("median")
def fee(p): return 0.07*p*(1-p)
def gap_ci(s,n=4000):
    g=s.groupby("gid",observed=True).agg(sm=("fav_mid","sum"),sw=("fav_won","sum"),nn=("fav_mid","size"))
    sm,sw,nn=g.sm.to_numpy(),g.sw.to_numpy(),g.nn.to_numpy()
    k=rng.integers(0,len(nn),size=(n,len(nn)))
    ci=np.percentile((sm[k]-sw[k]).sum(1)/nn[k].sum(1)*100,[2.5,97.5])
    return round((s.fav_mid.mean()-s.fav_won.mean())*100,1), round(ci[0],1), round(ci[1],1)
def row(label,s):
    g,lo,hi=gap_ci(s)
    return {"bucket":label,"games":int(s.gid.nunique()),"obs":int(len(s)),
            "priced":round(float(s.fav_mid.mean()),3),"realized":round(float(s.fav_won.mean()),3),
            "gap":g,"ci_lo":lo,"ci_hi":hi}

# 1. by size of price drop
s0=d[d.pre_fav>=.70].copy()
s0["db"]=pd.cut(s0["drop"],[-1,0,.1,.2,.3,.45,1.0],
    labels=["No drop","Fell 0-10c","Fell 10-20c","Fell 20-30c","Fell 30-45c","Fell 45c+"])
by_drop=[row(str(b),s) for b,s in s0.groupby("db",observed=True) if s.gid.nunique()>=10]
json.dump(by_drop,open("data_by_drop.json","w"),indent=1)

# 2. by game state
by_state=[row(n,s) for n,s in [
  ("Favorite leading", d[(d.pre_fav>=.75)&(d.fav_marg>0)]),
  ("Scores tied",      d[(d.pre_fav>=.75)&(d.fav_marg==0)]),
  ("Favorite trailing",d[(d.pre_fav>=.75)&(d.fav_marg<0)])]]
json.dump(by_state,open("data_by_state.json","w"),indent=1)

# 3. the exact scenario
sc=[]
for thr,nm in [(.70,"Pregame 70c+"),(.80,"Pregame 80c+")]:
    for lo_,hi_,mn in [(-3,-1,"Down 1-3"),(-7,-4,"Down 4-7"),(-14,-8,"Down 8-14")]:
        s=d[(d.pre_fav>=thr)&(d.fav_marg>=lo_)&(d.fav_marg<=hi_)]
        if s.gid.nunique()<8: continue
        r=row(mn,s); r["fav"]=nm; sc.append(r)
json.dump(sc,open("data_scenario.json","w"),indent=1)

# 4. strategy backtests
def bt(sub,label,side,liq=None):
    if liq is not None: sub=sub[sub.gspr<=liq]
    if sub.gid.nunique()<10: return None
    f0=sub.sort_values("ts").groupby("gid").first()
    px=np.clip((f0.fav_ask if side=="fav" else f0.dog_ask).to_numpy(),.01,.99)
    wn=(f0.fav_won if side=="fav" else f0.dog_won).to_numpy()
    cost=px+fee(px); pnl=np.where(wn==1,1-cost,-cost)
    n=len(cost); k=rng.integers(0,n,size=(5000,n))
    lo,hi=np.percentile(pnl[k].sum(1)/cost[k].sum(1)*100,[2.5,97.5])
    return {"rule":label,"side":"Underdog" if side=="dog" else "Favorite","bets":int(n),
            "cost":round(float(cost.mean()),3),"winrate":round(float(wn.mean())*100,1),
            "roi":round(float(pnl.sum()/cost.sum()*100),1),
            "ci_lo":round(float(lo),1),"ci_hi":round(float(hi),1)}
strat=[r for r in [
 bt(d[(d.pre_fav>=.80)&(d["drop"]>=.25)],"Pregame 80c+ favorite has fallen 25c+","dog"),
 bt(d[(d.pre_fav>=.80)&(d["drop"]>=.35)],"Pregame 80c+ favorite has fallen 35c+","dog"),
 bt(d[(d.pre_fav>=.80)&(d.fav_marg<0)],"Pregame 80c+ favorite trails, any margin","dog"),
 bt(d[(d.pre_fav>=.65)&(d.fav_marg<0)],"Pregame 65c+ favorite trails, any margin","dog"),
 bt(d[(d.pre_fav>=.80)&(d["drop"]>=.25)],"Pregame 80c+ favorite has fallen 25c+","fav"),
 bt(d[(d.pre_fav>=.80)&(d.fav_marg<0)],"Pregame 80c+ favorite trails, any margin","fav"),
 bt(d[(d.pre_fav>=.80)&(d["drop"]>=.25)],"Pregame 80c+ fallen 25c+, liquid books only","fav",liq=2),
] if r]
json.dump(strat,open("data_strategy.json","w"),indent=1)

# 5. summary
h=d[(d.pre_fav>=.80)&(d.fav_marg>=-3)&(d.fav_marg<=-1)]
g,lo,hi=gap_ci(h)
base={}
for thr in (.70,.80):
    sub=d[d.pre_fav>=thr]; tot=sub.gid.nunique()
    tr=sub[sub.fav_marg<0]
    base[f"{int(thr*100)}"]={"games":int(tot),"trailed":int(tr.gid.nunique()),
        "pct":round(tr.gid.nunique()/tot*100),
        "fav_won_pct":round(float(tr.groupby("gid").fav_won.first().mean())*100)}
summary=[{"games":int(d.gid.nunique()),"obs":int(len(d)),
  "nfl_games":int(d[d.sport=="NFL"].gid.nunique()),"cfb_games":int(d[d.sport=="CFB"].gid.nunique()),
  "start":str(d.date.min()),"end":str(d.date.max()),
  "hv_priced":round(float(h.fav_mid.mean()),3),"hv_realized":round(float(h.fav_won.mean()),3),
  "hv_gap":g,"hv_ci_lo":lo,"hv_ci_hi":hi,"hv_games":int(h.gid.nunique()),
  "dog_roi":[r for r in strat if r["side"]=="Underdog" and "25c+" in r["rule"]][0]["roi"],
  "dog_ci_lo":[r for r in strat if r["side"]=="Underdog" and "25c+" in r["rule"]][0]["ci_lo"],
  "dog_ci_hi":[r for r in strat if r["side"]=="Underdog" and "25c+" in r["rule"]][0]["ci_hi"],
  "base70_pct":base["70"]["pct"],"base70_won":base["70"]["fav_won_pct"],
  "base80_pct":base["80"]["pct"],"base80_won":base["80"]["fav_won_pct"],
  "base80_games":base["80"]["games"],"base80_trailed":base["80"]["trailed"]}]
json.dump(summary,open("data_summary.json","w"),indent=1)
# 6. cost table
costs=[]
for lo_,hi_ in [(.05,.15),(.15,.25),(.25,.35),(.35,.45),(.45,.55),(.55,.70),(.70,.90)]:
    s=d[(d.dog_ask>=lo_)&(d.dog_ask<hi_)]
    if len(s)<100: continue
    sp=float(((s.k_ask-s.k_bid)*100).mean()); fe=float((fee(s.dog_ask)*100).mean())
    costs.append({"price":round((lo_+hi_)/2,2),"spread_c":round(sp,2),"fee_c":round(fe,2),
                  "hurdle_pp":round(sp/2+fe,2)})
json.dump(costs,open("data_costs.json","w"),indent=1)
print(json.dumps(summary[0],indent=1))
print("\nby_drop rows:",len(by_drop),"| by_state:",len(by_state),"| scenario:",len(sc),"| strategy:",len(strat),"| costs:",len(costs))
