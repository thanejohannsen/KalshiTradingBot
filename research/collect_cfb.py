"""Join Kalshi 1-minute live odds to ESPN play-by-play for college football games."""
import json, time, urllib.request, urllib.error, datetime as dt, re, csv, collections

KAL = "https://api.elections.kalshi.com/trade-api/v2"
ESPN = "https://site.api.espn.com/apis/site/v2/sports/football/college-football"
UA = {"Accept": "application/json", "User-Agent": "research-client/1.0"}
MON = {m: i + 1 for i, m in enumerate(
    ["JAN","FEB","MAR","APR","MAY","JUN","JUL","AUG","SEP","OCT","NOV","DEC"])}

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

def norm(s):
    if not s: return ""
    s = s.lower()
    s = s.replace("&", "and").replace("'", "")
    s = re.sub(r"\bst\.?\b", "state", s)
    s = re.sub(r"[^a-z0-9]", "", s)
    return s

def build_games():
    mks = json.load(open("kalshi_ncaaf_markets.json"))
    byev = collections.defaultdict(list)
    for m in mks: byev[m["event_ticker"]].append(m)
    out = []
    for ev, ms in byev.items():
        if len(ms) != 2: continue
        mm = re.match(r"KXNCAAFGAME-(\d{2})([A-Z]{3})(\d{2})([A-Z0-9]+)$", ev)
        if not mm: continue
        yy, mo, dd, _ = mm.groups()
        if mo not in MON: continue
        if set(x.get("result") for x in ms) - {"yes", "no"}: continue
        out.append({"ev": ev, "date": dt.date(2000 + int(yy), MON[mo], int(dd)),
                    "mk": {x["ticker"]: {"name": x.get("yes_sub_title") or "",
                                        "res": x.get("result")} for x in ms}})
    out.sort(key=lambda g: (g["date"], g["ev"]))
    return out

_sb = {}
def espn_on(date):
    k = date.strftime("%Y%m%d")
    if k in _sb: return _sb[k]
    d = _get(f"{ESPN}/scoreboard?dates={k}&limit=400")
    games = []
    if d:
        for e in d.get("events", []):
            try:
                c = e["competitions"][0]
                comp = {}
                for x in c["competitors"]:
                    t = x["team"]
                    comp[x["homeAway"]] = {
                        "forms": {norm(t.get("location")), norm(t.get("displayName")),
                                  norm(t.get("shortDisplayName")), norm(t.get("abbreviation")),
                                  norm(t.get("name"))} - {""},
                        "disp": t.get("displayName")}
                games.append({"id": e["id"], "date": c.get("date"),
                              "status": c["status"]["type"]["name"],
                              "home": comp["home"], "away": comp["away"]})
            except Exception: continue
    _sb[k] = games; time.sleep(0.25)
    return games

def team_score(kname, team):
    n = norm(kname)
    if not n: return 0
    if n in team["forms"]: return 2
    for f in team["forms"]:
        if len(n) >= 5 and len(f) >= 5 and (n in f or f in n): return 1
    return 0

def match_game(g):
    names = [v["name"] for v in g["mk"].values()]
    best, bestsc, second = None, 0, 0
    for dd in (0, 1, -1):
        for e in espn_on(g["date"] + dt.timedelta(days=dd)):
            # try both orientations
            for (a, b) in ((0, 1), (1, 0)):
                sh = team_score(names[a], e["home"]); sa = team_score(names[b], e["away"])
                if sh and sa:
                    sc = sh + sa
                    if sc > bestsc:
                        second = bestsc; bestsc = sc
                        best = (e, names[a])          # names[a] is the HOME team
                    elif sc > second: second = sc
    if not best or bestsc < 3: return None            # require a strong, clear match
    if bestsc == second: return None                  # ambiguous
    return best

def fnum(d, k):
    v = (d or {}).get(k)
    try: return float(v) if v is not None else None
    except Exception: return None

def main():
    games = build_games()
    print(f"kalshi cfb games: {len(games)}", flush=True)
    f = open("cfb_live_odds.csv", "w", newline=""); W = csv.writer(f)
    W.writerow(["event","date","espn_id","home","away","home_won","kick_ts","ts",
                "period","clock_s","secs_left","home_score","away_score",
                "k_last","k_bid","k_ask","espn_home_wp","pre_spread","pre_home_price"])
    ok = nomatch = nocandle = 0
    for i, g in enumerate(games):
        m = match_game(g)
        if not m: nomatch += 1; continue
        e, home_name = m
        if e["status"] != "STATUS_FINAL": nomatch += 1; continue
        # Kalshi market for the ESPN home team
        hk = next((t for t, v in g["mk"].items() if v["name"] == home_name), None)
        if not hk: nomatch += 1; continue
        home_won = 1 if g["mk"][hk]["res"] == "yes" else 0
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
            if pc.get("spread") is not None: spread = pc["spread"]; break
        st = int((kick - dt.timedelta(minutes=45)).timestamp())
        en = int((kick + dt.timedelta(minutes=300)).timestamp())
        d = _get(f"{KAL}/series/KXNCAAFGAME/markets/{hk}/candlesticks"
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
        hcode = hk.rsplit("-", 1)[1]
        acode = next(t for t in g["mk"] if t != hk).rsplit("-", 1)[1]
        for ts, per, cs, hs, as_, pid in plays:
            mi = int(ts.timestamp() // 60)
            c = cand.get(mi) or cand.get(mi - 1) or cand.get(mi + 1)
            if not c or c[0] is None: continue
            sl = (4 - min(per, 4)) * 900 + cs if (per and cs is not None and per <= 4) else None
            W.writerow([g["ev"], g["date"], e["id"], hcode, acode, home_won,
                        int(kick.timestamp()), int(ts.timestamp()), per, cs, sl, hs, as_,
                        c[0], c[1], c[2], wp.get(pid), spread, pre])
            n += 1
        if n: ok += 1
        if (i + 1) % 40 == 0:
            print(f"  {i+1}/{len(games)} ok={ok} nomatch={nomatch} nocandle={nocandle}", flush=True)
            f.flush()
    f.close()
    print(f"DONE ok={ok} nomatch={nomatch} nocandle={nocandle}", flush=True)

main()
