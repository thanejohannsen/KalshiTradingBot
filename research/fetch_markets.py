import json, time, urllib.request, urllib.error, collections
KAL="https://api.elections.kalshi.com/trade-api/v2"
UA={"Accept":"application/json","User-Agent":"research-client/1.0"}
def _get(url,tries=8,d0=1.5):
    d=d0
    for _ in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url,headers=UA),timeout=60) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            if e.code in (429,503,502): time.sleep(d); d*=1.8; continue
            return {"__err":e.code}
        except Exception: time.sleep(d); d*=1.8
    return None
out=[]; cur=None
for page in range(60):
    u=KAL+"/markets?series_ticker=KXNFLGAME&limit=1000&status=settled"
    if cur: u+="&cursor="+cur
    d=_get(u)
    if not d or "markets" not in d:
        print("stop at page",page,json.dumps(d)[:150] if d else "None"); break
    out+=d["markets"]; cur=d.get("cursor")
    print(f" page {page}: +{len(d['markets'])} total={len(out)}", flush=True)
    if not cur or not d["markets"]: break
    time.sleep(0.5)
print("TOTAL settled markets:", len(out))
byev=collections.defaultdict(list)
for m in out: byev[m.get("event_ticker")].append(m)
print("distinct events:", len(byev))
cnt=collections.Counter(len(v) for v in byev.values())
print("markets-per-event histogram:", dict(cnt))
res=collections.Counter(m.get("result") for m in out)
print("result values:", dict(res))
json.dump(out, open("kalshi_nfl_markets.json","w"))
print("saved kalshi_nfl_markets.json")
