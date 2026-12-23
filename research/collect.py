"""Join Kalshi 1-minute live odds to ESPN play-by-play for NFL games."""
import json, time, urllib.request, urllib.error, datetime as dt, re, csv, collections

KAL = "https://api.elections.kalshi.com/trade-api/v2"
ESPN = "https://site.api.espn.com/apis/site/v2/sports/football/nfl"
UA = {"Accept": "application/json", "User-Agent": "research-client/1.0"}
MONTHS = {m: i + 1 for i, m in enumerate(
    ["JAN","FEB","MAR","APR","MAY","JUN","JUL","AUG","SEP","OCT","NOV","DEC"])}
TEAMMAP = {"JAC": "JAX", "WAS": "WSH"}

def _get(url, tries=7, d0=1.5):
    d = d0
    for _ in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            if e.code in (429, 502, 503): time.sleep(d); d *= 1.8; continue
            return None
        except Exception:
            time.sleep(d); d *= 1.8
    return None

def build_games():
    mks = json.load(open("kalshi_nfl_markets.json"))
    byev = collections.defaultdict(list)
    for m in mks: byev[m["event_ticker"]].append(m)
    games = []
    for ev, ms in byev.items():
        if len(ms) != 2: continue
        mm = re.match(r"KXNFLGAME-(\d{2})([A-Z]{3})(\d{2})([A-Z]+)$", ev)
        if not mm: continue
        yy, mon, dd, blob = mm.groups()
        if mon not in MONTHS: continue
        date = dt.date(2000 + int(yy), MONTHS[mon], int(dd))
        codes = {m["ticker"].rsplit("-", 1)[1]: m for m in ms}
        home = next((c for c in codes if blob.endswith(c) and len(c) < len(blob)), None)
        if not home: continue
        away = next(c for c in codes if c != home)
        res = {c: codes[c].get("result") for c in codes}
        if set(res.values()) - {"yes", "no"}: continue   # skips 'scalar' rows
        games.append({"ev": ev, "date": date, "home": home, "away": away,
                      "home_ticker": codes[home]["ticker"],
                      "home_won": 1 if res[home] == "yes" else 0})
    games.sort(key=lambda g: (g["date"], g["ev"]))
    return games

_sb = {}
def espn_on(date):
    k = date.strftime("%Y%m%d")
    if k in _sb: return _sb[k]
    d = _get(f"{ESPN}/scoreboard?dates={k}&limit=100")
    out = {}
    if d:
        for e in d.get("events", []):
            try:
                c = e["competitions"][0]
                tm = {x["homeAway"]: x["team"]["abbreviation"] for x in c["competitors"]}
                out[(tm["away"], tm["home"])] = {"id": e["id"], "date": c.get("date"),
                                                 "status": c["status"]["type"]["name"]}
            except Exception: continue
    _sb[k] = out; time.sleep(0.2)
    return out

def find_espn(g):
    a = TEAMMAP.get(g["away"], g["away"]); h = TEAMMAP.get(g["home"], g["home"])
    for dd in (0, 1, -1):
        got = espn_on(g["date"] + dt.timedelta(days=dd))
        if (a, h) in got: return got[(a, h)]
    return None

def fnum(d, k):
    v = (d or {}).get(k)
    try: return float(v) if v is not None else None
    except Exception: return None

def main():
    games = build_games()
    print(f"games parsed: {len(games)}", flush=True)
    f = open("nfl_live_odds.csv", "w", newline=""); W = csv.writer(f)
    W.writerow(["event","date","espn_id","home","away","home_won","kick_ts","ts",
                "period","clock_s","secs_left","home_score","away_score",
                "k_last","k_bid","k_ask","espn_home_wp","pre_spread","pre_home_price"])
    ok = nomatch = nocandle = 0
    for i, g in enumerate(games):
        e = find_espn(g)
        if not e or e["status"] != "STATUS_FINAL":
            nomatch += 1; continue
        s = _get(f"{ESPN}/summary?event={e['id']}")
        if not s: nomatch += 1; continue
        try: kick = dt.datetime.fromisoformat(e["date"].replace("Z", "+00:00"))
        except Exception: nomatch += 1; continue
        plays = []
        for dr in (s.get("drives", {}) or {}).get("previous", []) or []:
            for p in dr.get("plays", []) or []:
                wc = p.get("wallclock")
                if not wc: continue
                try: ts = dt.datetime.fromisoformat(wc.replace("Z", "+00:00"))
                except Exception: continue
                per = (p.get("period") or {}).get("number")
                clk = (p.get("clock") or {}).get("displayValue"); cs = None
                if clk and ":" in clk:
                    try:
                        a, b = clk.split(":")[:2]; cs = int(a) * 60 + int(b)
                    except Exception: cs = None
                plays.append((ts, per, cs, p.get("homeScore"), p.get("awayScore"), str(p.get("id"))))
        if len(plays) < 20: nomatch += 1; continue
        wp = {str(w.get("playId")): w.get("homeWinPercentage")
              for w in (s.get("winprobability") or [])}
        spread = None
        for pc in (s.get("pickcenter") or []):
            if pc.get("spread") is not None:
                spread = pc["spread"]
                if (pc.get("provider") or {}).get("name") == "DraftKings": break
        st = int((kick - dt.timedelta(minutes=45)).timestamp())
        en = int((kick + dt.timedelta(minutes=285)).timestamp())
        d = _get(f"{KAL}/series/KXNFLGAME/markets/{g['home_ticker']}/candlesticks"
                 f"?start_ts={st}&end_ts={en}&period_interval=1")
        time.sleep(0.5)
        if not d or "candlesticks" not in d: nocandle += 1; continue
        cand = {}
        for c in d["candlesticks"]:
            pr = c.get("price") or {}
            cand[int(c["end_period_ts"] // 60)] = (
                fnum(pr, "close_dollars"), fnum(c.get("yes_bid"), "close_dollars"),
                fnum(c.get("yes_ask"), "close_dollars"))
        if len(cand) < 30: nocandle += 1; continue
        km = int(kick.timestamp() // 60); pre = None
        for off in range(0, 31):
            v = cand.get(km - off)
            if v and v[0] is not None: pre = v[0]; break
        n = 0
        for ts, per, cs, hs, as_, pid in plays:
            mi = int(ts.timestamp() // 60)
            c = cand.get(mi) or cand.get(mi - 1) or cand.get(mi + 1)
            if not c or c[0] is None: continue
            sl = None
            if per and cs is not None:
                sl = (4 - min(per, 4)) * 900 + cs if per <= 4 else 0
            W.writerow([g["ev"], g["date"], e["id"], g["home"], g["away"], g["home_won"],
                        int(kick.timestamp()), int(ts.timestamp()), per, cs, sl, hs, as_,
                        c[0], c[1], c[2], wp.get(pid), spread, pre])
            n += 1
        if n: ok += 1
        if (i + 1) % 20 == 0:
            print(f"  {i+1}/{len(games)} ok={ok} nomatch={nomatch} nocandle={nocandle}", flush=True)
            f.flush()
    f.close()
    print(f"DONE ok={ok} nomatch={nomatch} nocandle={nocandle}", flush=True)

main()
