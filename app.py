import os, json, math, copy, re, random, unicodedata, requests
import pandas as pd
import numpy as np
import streamlit as st
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

st.set_page_config(
    page_title="NBA Pro Radar V3 QUANT",
    page_icon="🏀",
    layout="centered",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
.block-container {padding-top: 0.9rem; padding-bottom: 3.5rem; max-width: 740px;}
.stMetric {background-color: #161b22; padding: 10px 12px; border-radius: 10px; border: 1px solid #30363d;}
.sig-green {background:#102a1c; border-left:4px solid #2ea043; padding:9px 12px; border-radius:8px; margin:5px 0; font-size:0.90rem;}
.sig-gold  {background:#2a2210; border-left:4px solid #e3b341; padding:9px 12px; border-radius:8px; margin:5px 0; font-size:0.90rem;}
.sig-red   {background:#2d1416; border-left:4px solid #f85149; padding:9px 12px; border-radius:8px; margin:5px 0; font-size:0.90rem;}
.sig-blue  {background:#102235; border-left:4px solid #58a6ff; padding:9px 12px; border-radius:8px; margin:5px 0; font-size:0.90rem;}
.hero-box  {background:linear-gradient(135deg, #161b22 0%, #1c2430 100%); border:1px solid #388bfd55; padding:12px 14px; border-radius:12px; margin-bottom:12px;}
</style>
""", unsafe_allow_html=True)

APP_VERSION = "v3.0-quant"
DATA_FILE   = "uygulama_verisi_v3.json"
KASA_FILE   = "sanal_kasa_v3_gunluk.json"
ET          = ZoneInfo("America/New_York")
TR_TZ       = ZoneInfo("Europe/Istanbul")

# ==========================================================
# 0) HTTP SESSION (YENİDEN DENEME + DURUM KODU KONTROLÜ)
# ==========================================================
@st.cache_resource
def get_http():
    s = requests.Session()
    retry = Retry(total=3, backoff_factor=0.35, status_forcelist=[429, 500, 502, 503, 504])
    ad = HTTPAdapter(max_retries=retry, pool_connections=12, pool_maxsize=12)
    s.mount("https://", ad)
    s.headers.update({"User-Agent": "Mozilla/5.0"})
    return s

def safe_get_json(url, timeout=10):
    r = get_http().get(url, timeout=timeout)
    r.raise_for_status()
    return r.json()

# ==========================================================
# 1) MATEMATİK MOTORU: BVN İY/MS (EK A), BOOTSTRAP (EK D), CLV (EK E), KELLY (EK F)
# ==========================================================
SQ2 = math.sqrt(2.0)
_GX, _GW = np.polynomial.legendre.leggauss(64)
SIG_EFF = {"spread": 13.0, "total": 17.2}

def Phi(x):
    return 0.5 * (1.0 + math.erf(float(x) / SQ2))

def bvn_upper(h, k, rho):
    """P(X > h, Y > k) — Standart iki değişkenli normal (scipy gerekmez)."""
    a, b = float(h), max(float(h), 0.0) + 9.0
    x = 0.5 * (b - a) * _GX + 0.5 * (b + a)
    phi = np.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)
    s = math.sqrt(max(1e-9, 1.0 - rho * rho))
    inner = np.array([Phi((rho * xi - k) / s) for xi in x])
    return float(0.5 * (b - a) * np.sum(_GW * phi * inner))

def htft_probs_bvn(mu_ft, cfg):
    """Claude Ek A: 2.998 maçtan kalibre İki Değişkenli Normal İY/MS olasılıkları."""
    mu1 = cfg["beta"] * mu_ft + cfg["c"]
    s1, sF, r = cfg["s1"], cfg["sF"], cfg["rho"]
    pF  = Phi(mu_ft / sF)
    p11 = bvn_upper((0.5 - mu1) / s1, -mu_ft / sF, r)
    pX1 = max(0.0, bvn_upper((-0.5 - mu1) / s1, -mu_ft / sF, r) - p11)
    p21 = max(0.0, pF - p11 - pX1)
    p22 = bvn_upper((0.5 + mu1) / s1, mu_ft / sF, r)
    pX2 = max(0.0, bvn_upper((-0.5 + mu1) / s1, mu_ft / sF, r) - p22)
    p12 = max(0.0, (1.0 - pF) - p22 - pX2)
    return {"1/1": p11, "X/1": pX1, "2/1": p21, "1/2": p12, "X/2": pX2, "2/2": p22}

def simulate_bootstrap(ou, mu_ft, bs_cfg, seed=42):
    """Claude Ek D: 2.817 normal sezon maçının gerçek artık vektörleriyle tüm türev pazarlar."""
    rng = np.random.default_rng(seed)
    bank = np.asarray(bs_cfg["bank"], dtype=float)
    ot_bank = np.asarray(bs_cfg["ot_bank"], dtype=float)
    q_coef = bs_cfg["q_coef"]
    tie_w = float(bs_cfg.get("tie_w", 0.9))
    n = len(bank)

    qt, qm = {}, {}
    for i, q in enumerate(["q1", "q2", "q3", "q4"]):
        bt = q_coef[q]["bt"]
        bm = q_coef[q]["bm"]
        qt[q] = bt[0] * ou + bt[1] + bank[:, 2 * i]
        qm[q] = bm[0] * mu_ft + bm[1] + bank[:, 2 * i + 1]

    reg_tot = qt["q1"] + qt["q2"] + qt["q3"] + qt["q4"]
    reg_mg  = qm["q1"] + qm["q2"] + qm["q3"] + qm["q4"]
    tie = np.abs(reg_mg) < tie_w
    ot_draw = rng.choice(ot_bank, n)
    ft_tot = reg_tot + np.where(tie, ot_draw, 0.0)
    home_win = np.where(tie, rng.random(n) < 0.5, reg_mg > 0)
    # Uzatmada kazananın tipik farkı (toplam uzatma sayısının ~%28'i, en az 1 sayı)
    ot_mrg = np.where(home_win, np.maximum(1.0, np.round(ot_draw * 0.28)), -np.maximum(1.0, np.round(ot_draw * 0.28)))
    ft_mg = np.where(tie, ot_mrg, reg_mg)

    return {
        "qt": qt, "qm": qm,
        "h1_tot": qt["q1"] + qt["q2"],
        "h1_mg": qm["q1"] + qm["q2"],
        "ft_tot": ft_tot, "ft_mg": ft_mg,
        "home_win": home_win, "ot": tie
    }

def am_to_dec(val, allow_decimal=False):
    if val is None: return None
    s = str(val).strip().upper()
    if s in ("", "--", "NAN", "NONE", "OFF"): return None
    if s in ("EVEN", "EV", "PK", "PICK"): return 2.00
    try:
        v = float(s.replace("+", ""))
    except Exception:
        return None
    if v >= 100:  return round(1.0 + v / 100.0, 3)
    if v <= -100: return round(1.0 + 100.0 / abs(v), 3)
    if allow_decimal and 1.01 <= v <= 60.0: return round(v, 3)
    return None

def checked_home_spread(vegas_sp, h_ml, a_ml):
    """Claude 4a #3: Handikap işaretini moneyline ile doğrula; çelişki varsa sinyal üretme."""
    if vegas_sp is None or not h_ml or not a_ml or abs(vegas_sp) < 1.5:
        return vegas_sp, False
    if (vegas_sp < 0) != (h_ml < a_ml):
        return None, True
    return vegas_sp, False

def shrink_kelly_ref(p_model, p_market, odds, bank, k=0.10, kelly_frac=0.25, cap=0.02, min_ev=0.02):
    """Claude Ek F: Tabansız, piyasaya büzülmüş, tavanlı Kelly referansı."""
    if odds is None or odds <= 1.01 or bank <= 0:
        return 0.0
    p = p_market + k * (p_model - p_market)
    if p * odds - 1.0 < min_ev:
        return 0.0
    f = (p * odds - 1.0) / (odds - 1.0)
    return round(bank * min(kelly_frac * f, cap), 1)

def clv_and_ev_close(market_type, line_taken, odds_taken, close_home_sp, close_ou):
    """Claude Ek E: Gerçek kapanış çizgisine göre CLV (sayı) ve EV_kapanış."""
    if market_type == "Maç Toplam ÜST" and close_ou is not None:
        clv = float(close_ou) - float(line_taken)
        ev_c = Phi(clv / SIG_EFF["total"]) * float(odds_taken) - 1.0
        return round(clv, 2), round(ev_c, 4)
    if market_type == "Maç Toplam ALT" and close_ou is not None:
        clv = float(line_taken) - float(close_ou)
        ev_c = Phi(clv / SIG_EFF["total"]) * float(odds_taken) - 1.0
        return round(clv, 2), round(ev_c, 4)
    if market_type == "Handikap Ev" and close_home_sp is not None:
        clv = float(line_taken) - float(close_home_sp)
        ev_c = Phi(clv / SIG_EFF["spread"]) * float(odds_taken) - 1.0
        return round(clv, 2), round(ev_c, 4)
    if market_type == "Handikap Dep" and close_home_sp is not None:
        # Deplasmanın kapanış handikabı = -close_home_sp
        clv = float(line_taken) - (-float(close_home_sp))
        ev_c = Phi(clv / SIG_EFF["spread"]) * float(odds_taken) - 1.0
        return round(clv, 2), round(ev_c, 4)
    return None, None

# ==========================================================
# 2) İSİM NORMALİZASYONU & KIMLIK BAZLI SAKATLIK EŞLEŞTİRME
# ==========================================================
_SUFFIX = re.compile(r"\b(jr|sr|ii|iii|iv)\b")

def norm_name(n):
    s = unicodedata.normalize("NFKD", str(n or "")).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z\s]", " ", s)
    s = _SUFFIX.sub("", s)
    return " ".join(s.split())

def match_injured_players(player_list, espn_inj_list):
    """Claude 4a #2: Önce player_id, sonra tam normalize isim (alt dize asla yok!)."""
    by_id = {str(p["player_id"]): p for p in player_list if p.get("player_id")}
    by_nm = {norm_name(p["name"]): p for p in player_list if norm_name(p["name"])}
    hits, misses = [], []
    seen_pids = set()
    for o in espn_inj_list:
        p = by_id.get(str(o.get("id", "")))
        if p is None:
            k = norm_name(o.get("name", ""))
            p = by_nm.get(k) if k else None
        if p is not None:
            if p["player_id"] not in seen_pids:
                seen_pids.add(p["player_id"])
                hits.append({**p, "inj_tag": o.get("tag", "YOK"), "is_out": o.get("is_out", False)})
        else:
            misses.append(o)
    return hits, misses

def calc_onoff_injury_shock(team_players, out_ids, damp=0.65):
    """
    Claude Ek C (Dakika Dağıtımlı On/Off Şoku) + Takım Arkadaşı Eşdoğrusallık Sönümlemesi:
    - Denver gibi aynı 5'le oynayan oyunculardaki ham beta şişmesini damp=0.65 ile törpüler.
    - Eksik dakikaları kalan aktif rotasyona dakika paylarıyla dağıtır.
    """
    if not out_ids or not team_players:
        return 0.0
    out_set = set(str(x) for x in out_ids)
    # Aktif rotasyon havuzu (son 10 maçta >=2 kez oynamış veya seçili)
    rot = [p for p in team_players if p["min"] >= 9.0]
    if not rot:
        return 0.0
    out_ps = [p for p in rot if str(p["player_id"]) in out_set]
    if not out_ps:
        return 0.0
    rest_ps = [p for p in rot if str(p["player_id"]) not in out_set]
    tot_rest_min = sum(p["min"] for p in rest_ps)
    if tot_rest_min <= 0:
        return 0.0

    def eff_beta(p):
        # Ham On/Off beta ile GmSc/36 tabanlı bireysel önsele hafif geri çekme (collinearity koruması)
        b_ind = max(-5.0, min(7.5, (p["gmsc36"] - 11.2) * 0.52))
        return damp * (0.65 * p["beta"] + 0.35 * b_ind)

    out_min = sum(p["min"] for p in out_ps)
    delta = -sum((p["min"] / 48.0) * eff_beta(p) for p in out_ps)
    delta += sum((out_min * (p["min"] / tot_rest_min) / 48.0) * eff_beta(p) for p in rest_ps)
    return round(float(np.clip(delta, -8.5, 4.0)), 2)

# ==========================================================
# 3) DÜZELTİLMİŞ ELO + CANLI SENKRON (SIFIR SESSİZ HATA)
# ==========================================================
def elo_update_fixed(he, ae, h_reg, a_reg, hca=63.0, K=20.0):
    mg = h_reg - a_reg
    exp_h = 1.0 / (1.0 + 10.0 ** ((ae - (he + hca)) / 400.0))
    act = 1.0 if mg > 0 else (0.5 if mg == 0 else 0.0)
    if mg == 0:
        mult = 1.0
    else:
        win_diff = (he + hca - ae) if mg > 0 else (ae - (he + hca))
        mult = ((abs(mg) + 3.0) ** 0.8) / max(2.5, 7.5 + 0.006 * win_diff)
    k = K * mult
    return round(he + k * (act - exp_h), 1), round(ae - k * (act - exp_h), 1)

def apply_completed_game(ev, teams, d_iso):
    comp = ev["competitions"][0]
    if not comp["status"]["type"].get("completed", False):
        return 0
    comps = comp.get("competitors", [])
    if len(comps) != 2:
        return 0
    home = next((c for c in comps if c["homeAway"] == "home"), None)
    away = next((c for c in comps if c["homeAway"] == "away"), None)
    if not home or not away:
        return 0
    h, a = home["team"]["abbreviation"], away["team"]["abbreviation"]
    if h not in teams or a not in teams:
        return 0
    h_ls = [float(x.get("value", 0)) for x in home.get("linescores", [])]
    a_ls = [float(x.get("value", 0)) for x in away.get("linescores", [])]
    if len(h_ls) < 4 or len(a_ls) < 4:
        return 0
    h_pts, a_pts = float(home["score"]), float(away["score"])
    h_reg, a_reg = sum(h_ls[:4]), sum(a_ls[:4])
    mg = h_pts - a_pts

    teams[h]["elo"], teams[a]["elo"] = elo_update_fixed(teams[h]["elo"], teams[a]["elo"], h_reg, a_reg)

    # Yaklaşık tempo üzerinden off/def değerlerini de güncel tut (donuk kalmasın!)
    est_pace = max(88.0, (teams[h]["pace"] + teams[a]["pace"]) / 2.0)
    h_off_est = 100.0 * h_reg / est_pace
    a_off_est = 100.0 * a_reg / est_pace
    al = 0.14
    for tc, is_h, pts, opp, off_e, def_e, ql, oql, mv in [
        (h, True,  h_reg, a_reg, h_off_est, a_off_est, h_ls[:4], a_ls[:4], mg),
        (a, False, a_reg, h_reg, a_off_est, h_off_est, a_ls[:4], h_ls[:4], -mg),
    ]:
        t = teams[tc]
        t["last_date"] = d_iso
        t["recent_dates"] = (t.get("recent_dates", []) + [d_iso])[-8:]
        t["pts"] = round((1-al)*t["pts"] + al*pts, 2)
        t["opp"] = round((1-al)*t["opp"] + al*opp, 2)
        t["off"] = round((1-al)*t["off"] + al*off_e, 2)
        t["def"] = round((1-al)*t["def"] + al*def_e, 2)
        for qi in range(4):
            t[f"q{qi+1}"]  = round((1-al)*t[f"q{qi+1}"]  + al*ql[qi], 2)
            t[f"oq{qi+1}"] = round((1-al)*t[f"oq{qi+1}"] + al*oql[qi], 2)
        if is_h: t["home_m"] = round((1-al)*t["home_m"] + al*mv, 2)
        else:    t["away_m"] = round((1-al)*t["away_m"] + al*mv, 2)
    return 1

@st.cache_data(ttl=1800)
def load_and_sync_v3():
    if not os.path.exists(DATA_FILE):
        return None, 0, ["`uygulama_verisi_v3.json` dosyası bulunamadı!"], False
    with open(DATA_FILE, "r", encoding="utf-8") as f:
        paket = json.load(f)

    teams = paket["teams"]
    failures = []
    stale_error = False
    try:
        last_dt = datetime.strptime(paket["updated_at"], "%Y-%m-%d").date()
    except Exception:
        return paket, 0, ["JSON tarih alanı okunamadı."], True

    today_et = datetime.now(ET).date()
    gap_days = (today_et - last_dt).days
    if gap_days <= 0:
        return paket, 0, [], False
    if gap_days > 21:
        # Sessizce atlayıp updated_at'i ilerletme! Kullanıcıyı uyar.
        return paket, 0, [f"JSON paketi {gap_days} gün eski (>21 gün). Colab'dan taze paket üretin!"], True

    added = 0
    cur_d = last_dt + timedelta(days=1)
    last_ok_iso = paket["updated_at"]
    while cur_d <= today_et:
        d_str = cur_d.strftime("%Y%m%d")
        d_iso = cur_d.strftime("%Y-%m-%d")
        try:
            data = safe_get_json(f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={d_str}", timeout=8)
            day_ok = True
            for ev in data.get("events", []):
                try:
                    added += apply_completed_game(ev, teams, d_iso)
                except Exception as e:
                    day_ok = False
                    failures.append(f"{d_iso} maç {ev.get('id')}: {type(e).__name__}")
            if day_ok:
                last_ok_iso = d_iso
        except Exception as e:
            failures.append(f"{d_iso} gün çekilemedi: {type(e).__name__}")
        cur_d += timedelta(days=1)

    if added > 0 and not failures:
        paket["updated_at"] = last_ok_iso
        paket["total_games"] = int(paket.get("total_games", 0)) + added
    return paket, added, failures, stale_error

# ==========================================================
# 4) ESPN CANLI MAÇLAR, SAKATLIKLAR & CORE KAPANIŞ ORANLARI
# ==========================================================
@st.cache_data(ttl=300)
def fetch_upcoming_games():
    games, seen = [], set()
    now_et = datetime.now(ET)
    errors = []
    for off in [0, 1]:
        d_str = (now_et + timedelta(days=off)).strftime("%Y%m%d")
        try:
            r = safe_get_json(f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={d_str}", timeout=10)
            for ev in r.get("events", []):
                eid = str(ev["id"])
                if eid in seen: continue
                comp = ev["competitions"][0]
                st_type = comp["status"]["type"]
                if st_type.get("completed", False): continue
                comps = comp.get("competitors", [])
                if len(comps) != 2: continue
                home = next((c for c in comps if c["homeAway"] == "home"), None)
                away = next((c for c in comps if c["homeAway"] == "away"), None)
                if not home or not away: continue
                h_abbr, a_abbr = home["team"]["abbreviation"], away["team"]["abbreviation"]

                try:
                    dt_utc = datetime.fromisoformat(ev["date"].replace("Z", "+00:00"))
                    dt_tr = dt_utc.astimezone(TR_TZ).strftime("%d.%m %H:%M")
                    game_et_date = dt_utc.astimezone(ET).date().strftime("%Y-%m-%d")
                except Exception:
                    dt_tr, game_et_date = d_str, None

                odds_list = comp.get("odds", [])
                vegas_ou, vegas_sp, vegas_det, h_ml, a_ml, prov = None, None, "", None, None, ""
                sp_conflict = False
                if odds_list:
                    o0 = odds_list[0]
                    prov = (o0.get("provider") or {}).get("name", "")
                    vegas_ou = o0.get("overUnder")
                    vegas_det = str(o0.get("details") or "").strip()
                    if vegas_det.upper() in ("EVEN", "PK", "PICK"):
                        vegas_sp = 0.0
                    elif vegas_det:
                        parts = vegas_det.split()
                        if len(parts) == 2:
                            try:
                                sp_v = float(parts[1])
                                if parts[0] == h_abbr: vegas_sp = sp_v
                                elif parts[0] == a_abbr: vegas_sp = -sp_v
                            except Exception:
                                pass
                    h_ml = am_to_dec((o0.get("homeTeamOdds") or {}).get("moneyLine"))
                    a_ml = am_to_dec((o0.get("awayTeamOdds") or {}).get("moneyLine"))
                    vegas_sp, sp_conflict = checked_home_spread(vegas_sp, h_ml, a_ml)

                seen.add(eid)
                games.append({
                    "id": eid, "time_tr": dt_tr, "et_date": game_et_date,
                    "home": h_abbr, "away": a_abbr, "provider": prov,
                    "vegas_ou": float(vegas_ou) if vegas_ou else None,
                    "vegas_sp": float(vegas_sp) if vegas_sp is not None else None,
                    "sp_conflict": sp_conflict,
                    "vegas_det": vegas_det, "h_ml": h_ml, "a_ml": a_ml,
                })
        except Exception as e:
            errors.append(f"{d_str}: {type(e).__name__}")
    return games, errors

@st.cache_data(ttl=300)
def fetch_game_injuries(event_id):
    inj_map = {}
    try:
        s = safe_get_json(f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary?event={event_id}", timeout=10)
        for tb in s.get("injuries", []):
            abbr = tb.get("team", {}).get("abbreviation", "")
            plist = []
            for it in tb.get("injuries", []):
                st_str = str(it.get("status") or "").strip()
                if st_str in ("Out", "Doubtful", "Questionable", "Day-To-Day"):
                    ath = it.get("athlete") or {}
                    tag_map = {"Out": "YOK", "Doubtful": "ŞÜPH", "Questionable": "BELİR", "Day-To-Day": "GÜNLÜK"}
                    plist.append({
                        "id": str(ath.get("id", "")),
                        "name": ath.get("displayName", ath.get("shortName", "")),
                        "tag": tag_map.get(st_str, st_str),
                        "is_out": st_str == "Out"
                    })
            inj_map[abbr] = plist
    except Exception:
        pass
    return inj_map

@st.cache_data(ttl=300)
def fetch_recent_results():
    results = {}
    now_et = datetime.now(ET)
    for off in [0, -1, -2, -3, -4]:
        d_str = (now_et + timedelta(days=off)).strftime("%Y%m%d")
        try:
            r = safe_get_json(f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={d_str}", timeout=10)
            for ev in r.get("events", []):
                comp = ev["competitions"][0]
                if not comp["status"]["type"].get("completed", False): continue
                comps = comp.get("competitors", [])
                home = next((c for c in comps if c["homeAway"] == "home"), None)
                away = next((c for c in comps if c["homeAway"] == "away"), None)
                if not home or not away: continue
                h_ls = [float(x.get("value", 0)) for x in home.get("linescores", [])]
                a_ls = [float(x.get("value", 0)) for x in away.get("linescores", [])]
                if len(h_ls) < 4 or len(a_ls) < 4: continue
                results[str(ev["id"])] = {
                    "home": home["team"]["abbreviation"], "away": away["team"]["abbreviation"],
                    "h_pts": float(home["score"]), "a_pts": float(away["score"]),
                    "h_1h": h_ls[0] + h_ls[1], "a_1h": a_ls[0] + a_ls[1],
                    "q1": h_ls[0] + a_ls[0], "q2": h_ls[1] + a_ls[1],
                    "q3": h_ls[2] + a_ls[2], "q4": h_ls[3] + a_ls[3],
                }
        except Exception:
            pass
    return results

def fetch_closing_odds_core(event_id, h_abbr, a_abbr):
    """V11'deki doğrulanmış ESPN Core Odds adresinden gerçek kapanış çizgisini çeker (CLV için!)."""
    url = f"https://sports.core.api.espn.com/v2/sports/basketball/leagues/nba/events/{event_id}/competitions/{event_id}/odds"
    try:
        items = safe_get_json(url, timeout=10).get("items", []) or []
        for it in items[:3]:
            if isinstance(it, dict) and "$ref" in it and "provider" not in it:
                it = safe_get_json(it["$ref"], timeout=8)
            sp_c, ou_c = None, None
            det = str(it.get("details") or "").strip()
            if det.upper() in ("EVEN", "PK", "PICK"):
                sp_c = 0.0
            elif det:
                ps = det.split()
                if len(ps) == 2:
                    try:
                        v = float(ps[1])
                        sp_c = v if ps[0] == h_abbr else (-v if ps[0] == a_abbr else None)
                    except Exception:
                        pass
            if it.get("overUnder") is not None:
                try:
                    ou_c = float(it.get("overUnder"))
                except Exception:
                    pass
            if sp_c is not None or ou_c is not None:
                return sp_c, ou_c
    except Exception:
        pass
    return None, None

# ==========================================================
# 5) V3 QUANT ANALİZ MOTORU (RIDGE CLV + ON/OFF + BOOTSTRAP)
# ==========================================================
def calc_fatigue(team_dict, game_et_date_str):
    if not game_et_date_str:
        return 2, 0, 0
    try:
        gd = datetime.strptime(game_et_date_str, "%Y-%m-%d").date()
        ld = datetime.strptime(team_dict["last_date"], "%Y-%m-%d").date()
        rest = max(1, min(5, (gd - ld).days))
    except Exception:
        return 2, 0, 0
    b2b = 1 if rest == 1 else 0
    g3 = 0
    for ds in set(team_dict.get("recent_dates", [])):
        try:
            dd = datetime.strptime(ds, "%Y-%m-%d").date()
            if 1 <= (gd - dd).days <= 3: g3 += 1
        except Exception:
            pass
    return rest, b2b, (1 if g3 >= 2 else 0)

def eval_ridge_model(m_cfg, fdict):
    val = float(m_cfg["intercept"])
    for fname, mn, sc, cf in zip(m_cfg["features"], m_cfg["mean"], m_cfg["scale"], m_cfg["coef"]):
        val += ((float(fdict[fname]) - mn) / max(1e-6, sc)) * cf
    return round(val, 2)

def analyze_match_v3(paket, h_code, a_code, vegas_sp, vegas_ou, game_et_date,
                     h_out_ids=None, a_out_ids=None, apply_shock_to_market=True):
    teams = paket["teams"]
    players = paket["players"]
    ht, at = teams.get(h_code), teams.get(a_code)
    if not ht or not at:
        return None

    h_rest, h_b2b, h_3in4 = calc_fatigue(ht, game_et_date)
    a_rest, a_b2b, a_3in4 = calc_fatigue(at, game_et_date)

    # 1) Ham Toplamsal Model (Colab V3 ile birebir aynı!)
    lg_rtg = float(paket.get("league_avg_rtg", 114.0))
    ot_add = float(paket.get("ot_add", 1.13))
    exp_pace = (ht["pace"] + at["pace"]) / 2.0
    h_exp_reg = exp_pace * (ht["off"] + at["def"] - lg_rtg) / 100.0
    a_exp_reg = exp_pace * (at["off"] + ht["def"] - lg_rtg) / 100.0

    model_tot_raw = h_exp_reg + a_exp_reg + ot_add
    elo_mrg = (ht["elo"] - at["elo"]) / 25.0 + 1.55
    model_mrg_raw = 0.50 * (h_exp_reg - a_exp_reg) + 0.50 * elo_mrg

    # 2) Gerçek Büzülmüş On/Off Taze Sakatlık Şoku (Ek C)
    h_shock = calc_onoff_injury_shock(players.get(h_code, []), h_out_ids)  # negatif = ev zayıflar
    a_shock = calc_onoff_injury_shock(players.get(a_code, []), a_out_ids)  # negatif = dep zayıflar
    net_shock_mrg = round(h_shock - a_shock, 2)
    # Sakatlık toplam sayıya etkisi (genelde fark şokunun ~%45'i kadar net skor düşüşü)
    tot_shock = round(0.45 * (h_shock + a_shock), 2)

    # 3) Öğrenilmiş RidgeCV Çizgi Hareketi (CLV) Tahmini (Ek B)
    pred_dtot, pred_dsp = None, None
    if vegas_ou is not None:
        ft = {
            "gap_tot": model_tot_raw - vegas_ou, "ou_open": vegas_ou,
            "b2b_sum": h_b2b + a_b2b, "t34_sum": h_3in4 + a_3in4, "exp_pace": exp_pace
        }
        pred_dtot = eval_ridge_model(paket["clv_models"]["d_tot"], ft)
    if vegas_sp is not None:
        fs = {
            "gap_sp": model_mrg_raw + vegas_sp, "sp_open": vegas_sp,
            "b2b_diff": a_b2b - h_b2b, "t34_diff": a_3in4 - h_3in4, "rest_diff": h_rest - a_rest
        }
        pred_dsp = eval_ridge_model(paket["clv_models"]["d_sp"], fs)

    # 4) Öğrenilmiş Harmanlama (w_open = 0.04 / 0.076) + Taze Sakatlık Şoku = Adil Beklenti
    bw = paket["blend_w"]
    shock_mult = 1.0 if apply_shock_to_market else 0.0
    if vegas_ou is not None:
        fair_tot = vegas_ou + bw["tot_open"] * (model_tot_raw - vegas_ou) + shock_mult * tot_shock
    else:
        fair_tot = model_tot_raw + tot_shock

    if vegas_sp is not None:
        mkt_mrg = -vegas_sp
        fair_mrg = mkt_mrg + bw["sp_open"] * (model_mrg_raw - mkt_mrg) + shock_mult * net_shock_mrg
    else:
        fair_mrg = model_mrg_raw + net_shock_mrg

    # 5) 2.817 Maçlık Artık Bootstrap (Ek D) & BVN İY/MS (Ek A)
    sim = simulate_bootstrap(fair_tot, fair_mrg, paket["bootstrap"])
    htft = htft_probs_bvn(fair_mrg, paket["htft_bvn"])

    return {
        "model_tot_raw": round(model_tot_raw, 1),
        "model_mrg_raw": round(model_mrg_raw, 1),
        "fair_tot": round(fair_tot, 1),
        "fair_mrg": round(fair_mrg, 1),
        "h_shock": h_shock, "a_shock": a_shock, "net_shock_mrg": net_shock_mrg, "tot_shock": tot_shock,
        "pred_dtot": pred_dtot, "pred_dsp": pred_dsp,
        "h_b2b": h_b2b, "a_b2b": a_b2b, "h_3in4": h_3in4, "a_3in4": a_3in4,
        "h_elo": ht["elo"], "a_elo": at["elo"],
        "sim": sim, "htft": htft,
        "q_means": {q: round(float(np.mean(sim["qt"][q])), 1) for q in ["q1", "q2", "q3", "q4"]},
        "h1_mean": round(float(np.mean(sim["h1_tot"])), 1),
        "p_hw": float(np.mean(sim["home_win"])),
        "p_ot": float(np.mean(sim["ot"]))
    }

def market_prob_from_sim(an, pazar, barem):
    sim = an["sim"]
    br = float(barem or 0.0)
    if pazar == "İY/MS 1/1 (Ev/Ev)": return an["htft"]["1/1"]
    if pazar == "İY/MS 2/2 (Dep/Dep)": return an["htft"]["2/2"]
    if pazar == "Maç Sonucu 1 (Ev)": return an["p_hw"]
    if pazar == "Maç Sonucu 2 (Dep)": return 1.0 - an["p_hw"]
    if pazar == "Maç Toplam ÜST": return float(np.mean(sim["ft_tot"] > br))
    if pazar == "Maç Toplam ALT": return float(np.mean(sim["ft_tot"] < br))
    if pazar == "Handikap Ev":  return float(np.mean((sim["ft_mg"] + br) > 0))
    if pazar == "Handikap Dep": return float(np.mean((-sim["ft_mg"] + br) > 0))
    if pazar == "1. Yarı ÜST":  return float(np.mean(sim["h1_tot"] > br))
    if pazar == "1. Yarı ALT":  return float(np.mean(sim["h1_tot"] < br))
    if pazar == "2. Çeyrek ALT": return float(np.mean(sim["qt"]["q2"] < br))
    if pazar == "2. Çeyrek ÜST": return float(np.mean(sim["qt"]["q2"] > br))
    if pazar == "3. Çeyrek ÜST": return float(np.mean(sim["qt"]["q3"] > br))
    if pazar == "3. Çeyrek ALT": return float(np.mean(sim["qt"]["q3"] < br))
    return 0.50

# ==========================================================
# 6) KALICI GÜNLÜK & OTOMATİK SONUÇ + CLV GÜNCELLEME
# ==========================================================
def load_kasa():
    if "kasa_v3" not in st.session_state:
        if os.path.exists(KASA_FILE):
            try:
                with open(KASA_FILE, "r", encoding="utf-8") as f:
                    st.session_state.kasa_v3 = json.load(f)
            except Exception:
                st.session_state.kasa_v3 = {"baslangic": 10000.0, "bahisler": [], "iddaa_arsiv": []}
        else:
            st.session_state.kasa_v3 = {"baslangic": 10000.0, "bahisler": [], "iddaa_arsiv": []}
    if "kupon_v3" not in st.session_state:
        st.session_state.kupon_v3 = []
    st.session_state.kasa_v3.setdefault("iddaa_arsiv", [])
    return st.session_state.kasa_v3

def save_kasa(data):
    st.session_state.kasa_v3 = data
    try:
        with open(KASA_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except Exception:
        pass

def eval_leg_result(event_id, pazar, barem, res_map):
    if event_id not in res_map:
        return "Bekliyor"
    r = res_map[event_id]
    br = float(barem or 0.0)
    if pazar == "Maç Sonucu 1 (Ev)": return "Kazandı" if r["h_pts"] > r["a_pts"] else "Kaybetti"
    if pazar == "Maç Sonucu 2 (Dep)": return "Kazandı" if r["a_pts"] > r["h_pts"] else "Kaybetti"
    if pazar == "İY/MS 1/1 (Ev/Ev)": return "Kazandı" if (r["h_1h"] > r["a_1h"] and r["h_pts"] > r["a_pts"]) else "Kaybetti"
    if pazar == "İY/MS 2/2 (Dep/Dep)": return "Kazandı" if (r["a_1h"] > r["h_1h"] and r["a_pts"] > r["h_pts"]) else "Kaybetti"
    if pazar == "Maç Toplam ÜST":
        t = r["h_pts"] + r["a_pts"]
        return "İade" if t == br else ("Kazandı" if t > br else "Kaybetti")
    if pazar == "Maç Toplam ALT":
        t = r["h_pts"] + r["a_pts"]
        return "İade" if t == br else ("Kazandı" if t < br else "Kaybetti")
    if pazar == "Handikap Ev":
        d = r["h_pts"] + br - r["a_pts"]
        return "İade" if d == 0 else ("Kazandı" if d > 0 else "Kaybetti")
    if pazar == "Handikap Dep":
        d = r["a_pts"] + br - r["h_pts"]
        return "İade" if d == 0 else ("Kazandı" if d > 0 else "Kaybetti")
    if pazar == "1. Yarı ÜST":
        t = r["h_1h"] + r["a_1h"]
        return "İade" if t == br else ("Kazandı" if t > br else "Kaybetti")
    if pazar == "1. Yarı ALT":
        t = r["h_1h"] + r["a_1h"]
        return "İade" if t == br else ("Kazandı" if t < br else "Kaybetti")
    if pazar == "2. Çeyrek ALT": return "İade" if r["q2"] == br else ("Kazandı" if r["q2"] < br else "Kaybetti")
    if pazar == "2. Çeyrek ÜST": return "İade" if r["q2"] == br else ("Kazandı" if r["q2"] > br else "Kaybetti")
    if pazar == "3. Çeyrek ÜST": return "İade" if r["q3"] == br else ("Kazandı" if r["q3"] > br else "Kaybetti")
    if pazar == "3. Çeyrek ALT": return "İade" if r["q3"] == br else ("Kazandı" if r["q3"] < br else "Kaybetti")
    return "Bekliyor"

# ==========================================================
# ANA ARAYÜZ
# ==========================================================
paket, synced_cnt, sync_warns, stale_err = load_and_sync_v3()
kasa = load_kasa()

st.markdown("## 🏀 NBA Pro Radar `V3.0 QUANT`")
if not paket:
    st.error("⚠️ `uygulama_verisi_v3.json` GitHub deposunda bulunamadı! Önce dosyayı yükle.")
    st.stop()

st.caption(f"Sürüm: {APP_VERSION} | {paket['total_games']:,} Maç | Güncelleme: {paket['updated_at']} (+{synced_cnt} canlı) | Bootstrap: {len(paket['bootstrap']['bank'])} maç")

if stale_err:
    for w in sync_warns:
        st.error(f"🚨 {w}")
elif sync_warns:
    st.warning(f"⚠️ Senkron uyarıları ({len(sync_warns)}): " + "; ".join(sync_warns[:3]))

games, g_errs = fetch_upcoming_games()
if g_errs:
    st.warning("⚠️ ESPN bülten uyarısı: " + ", ".join(g_errs))

tab1, tab2, tab3, tab4 = st.tabs([
    "📡 V3 Radar",
    "🎯 Bayat Fiyat & EV",
    "🎫 Kupon (2-3'lü)",
    "📊 CLV & Kasa"
])

# ==========================================================
# SEKME 1: V3 QUANT RADAR (ON/OFF ŞOK + ÇİZGİ HAREKETİ + ADİL ORANLAR)
# ==========================================================
with tab1:
    if not games:
        st.info("Şu an yaklaşan NBA maçı görünmüyor. Maç günleri bülten otomatik düşer.")
    else:
        st.markdown(
            "<div class='hero-box'><b>🧭 V3 QUANT KURALI:</b> Kapanışa karşı kutu skoru ağırlığımız sıfırdır. "
            "Burada 2 gerçek avantajı takip ediyoruz: <b>(1) Taze On/Off Sakatlık Şoku</b> (son 10 maçta oynayan yıldız yeni düştüyse) "
            "ve <b>(2) Bayat İddaa / Erken Çizgi Fiyatı</b>.</div>",
            unsafe_allow_html=True
        )
        for g in games:
            inj = fetch_game_injuries(g["id"])
            h_hits, h_miss = match_injured_players(paket["players"].get(g["home"], []), inj.get(g["home"], []))
            a_hits, a_miss = match_injured_players(paket["players"].get(g["away"], []), inj.get(g["away"], []))

            # SADECE taze eksikleri (OUT + son 10 maçta >=3 oynamış!) otomatik şoka dahil et!
            h_fresh_out = [p["player_id"] for p in h_hits if p["is_out"] and p["played_l10"] >= 3]
            a_fresh_out = [p["player_id"] for p in a_hits if p["is_out"] and p["played_l10"] >= 3]
            h_old_out   = [p["name"] for p in h_hits if p["is_out"] and p["played_l10"] < 3]
            a_old_out   = [p["name"] for p in a_hits if p["is_out"] and p["played_l10"] < 3]

            an = analyze_match_v3(
                paket, g["home"], g["away"], g["vegas_sp"], g["vegas_ou"], g["et_date"],
                h_fresh_out, a_fresh_out, apply_shock_to_market=False
            )
            if not an:
                continue

            with st.container(border=True):
                c1, c2 = st.columns([3, 1])
                c1.markdown(f"### {g['home']} vs {g['away']}")
                c2.caption(f"🕒 {g['time_tr']}")

                if g["sp_conflict"]:
                    st.error("🚨 Handikap-Moneyline işaret çelişkisi tespit edildi! Bu maçta handikap sinyali kapatıldı.")

                tags = [f"Elo: {an['h_elo']:.0f} vs {an['a_elo']:.0f}"]
                if g["provider"]: tags.append(f"Ref: {g['provider']}")
                if an["h_b2b"]: tags.append(f"⚠️ **{g['home']} B2B**")
                if an["a_b2b"]: tags.append(f"⚠️ **{g['away']} B2B**")
                if an["h_3in4"]: tags.append(f"😴 {g['home']} 3g/4m")
                if an["a_3in4"]: tags.append(f"😴 {g['away']} 3g/4m")
                st.caption(" | ".join(tags))

                m1, m2, m3 = st.columns(3)
                m1.metric("Piyasa / Adil Top", f"{g['vegas_ou'] or '-'} / {an['fair_tot']:.1f}", f"Ham: {an['model_tot_raw']:.1f}")
                m2.metric("Handikap / Kazanma", g["vegas_det"] or "-", f"Ev %{an['p_hw']*100:.0f} | Dep %{(1-an['p_hw'])*100:.0f}")
                sh_txt = f"{an['net_shock_mrg']:+.1f} sy" if (h_fresh_out or a_fresh_out) else "0.0 sy"
                m3.metric("Taze On/Off Şok", sh_txt, f"Ev:{an['h_shock']:+.1f} Dep:{an['a_shock']:+.1f}")

                # BVN İY/MS & Bootstrap Çeyrek Adil Değerleri
                p11, p22 = an["htft"]["1/1"], an["htft"]["2/2"]
                st.caption(
                    f"📐 **Adil İY/MS (BVN):** 1/1 `%{p11*100:.1f}` (Adil `{1/max(0.02,p11):.2f}`) • "
                    f"2/2 `%{p22*100:.1f}` (Adil `{1/max(0.02,p22):.2f}`) | Uzatma: `%{an['p_ot']*100:.1f}`"
                )
                qm = an["q_means"]
                st.caption(f"⏱️ **Bootstrap Beklentisi:** 1Y `{an['h1_mean']}` | 1Ç:`{qm['q1']}` • 2Ç:`{qm['q2']}` • 3Ç:`{qm['q3']}` • 4Ç:`{qm['q4']}`")

                # Sakatlık Röntgeni (Taze vs Eski net ayrılmış!)
                if h_hits:
                    st.caption(f"🏥 {g['home']}: " + ", ".join(
                        f"{p['name']}({p['inj_tag']}|{'TAZE' if p['played_l10']>=3 else 'ESKİ'})" for p in h_hits[:5]
                    ))
                if a_hits:
                    st.caption(f"🏥 {g['away']}: " + ", ".join(
                        f"{p['name']}({p['inj_tag']}|{'TAZE' if p['played_l10']>=3 else 'ESKİ'})" for p in a_hits[:5]
                    ))
                if h_miss or a_miss:
                    st.caption("ℹ️ Eşleşmeyen sakat kaydı (rotasyon dışı): " + ", ".join(x["name"] for x in (h_miss + a_miss)[:4]))

                # Sinyaller: Sadece Bilimsel Temelli (1) Taze On/Off Şoku ve (2) Zamanlama/Çizgi Hareketi
                if abs(an["net_shock_mrg"]) >= 2.0:
                    st.markdown(
                        f"<div class='sig-green'>⚡ <b>TAZE ON/OFF SAKATLIK ŞOKU ({an['net_shock_mrg']:+.1f} sy):</b> "
                        f"Son 10 maçta aktif olan önemli oyuncu YOK! 2. Sekmede piyasanın bu habere henüz kayıp kaymadığını kontrol et.</div>",
                        unsafe_allow_html=True
                    )
                if an["pred_dtot"] is not None and abs(an["pred_dtot"]) >= 1.2:
                    yon_m = "YUKARI (ÜST yönüne)" if an["pred_dtot"] > 0 else "AŞAĞI (ALT yönüne)"
                    st.markdown(
                        f"<div class='sig-blue'>📈 <b>ZAMANLAMA RADARI (RidgeCV):</b> Toplam baremin kapanışa <b>{an['pred_dtot']:+.1f} sy {yon_m}</b> "
                        f"kayması bekleniyor (Not: Çoğu halk hareketidir; kendi fikrin bu yöndeyse erken al, ters yöndeyse bekle!).</div>",
                        unsafe_allow_html=True
                    )

# ==========================================================
# SEKME 2: BAYAT İDDAA FİYATI DEDEKTÖRÜ & EV / ARŞİV MOTORU
# ==========================================================
with tab2:
    st.markdown("### 🎯 Bayat Fiyat Dedektörü (Bootstrap + On/Off + EV)")
    if games:
        g_lbls = [f"{g['home']} vs {g['away']} ({g['time_tr']})" for g in games]
        s_idx = st.selectbox("Maç Seç:", range(len(games)), format_func=lambda i: g_lbls[i])
        sg = games[s_idx]
        h_code, a_code = sg["home"], sg["away"]
        v_sp, v_ou, ev_id, et_d = sg["vegas_sp"], sg["vegas_ou"], sg["id"], sg["et_date"]
        gl_h_ml, gl_a_ml = sg["h_ml"], sg["a_ml"]
        inj = fetch_game_injuries(ev_id)
        h_hits, _ = match_injured_players(paket["players"].get(h_code, []), inj.get(h_code, []))
        a_hits, _ = match_injured_players(paket["players"].get(a_code, []), inj.get(a_code, []))
        # Varsayılan: Sadece TAZE eksikler (played_l10 >= 3)
        def_h_ids = {p["player_id"] for p in h_hits if p["is_out"] and p["played_l10"] >= 3}
        def_a_ids = {p["player_id"] for p in a_hits if p["is_out"] and p["played_l10"] >= 3}
    else:
        t_list = sorted(paket["teams"].keys())
        c1, c2 = st.columns(2)
        h_code = c1.selectbox("Ev Sahibi", t_list, index=0)
        a_code = c2.selectbox("Deplasman", t_list, index=1)
        v_sp, v_ou, ev_id, et_d, gl_h_ml, gl_a_ml = None, None, "manual", None, None, None
        def_h_ids, def_a_ids = set(), set()

    st.caption("🏥 **Taze Sakatlık Seçimi:** Sadece piyasanın HENÜZ fiyatlamadığı (az önce düşen) eksikleri işaretle! Uzun süreli sakatlar `ESKİ` etiketiyle görünür.")
    apply_sh = st.toggle("⚡ Seçili Taze Sakatlık Şokunu Piyasa Çizgisine Ekle (Haber henüz fiyatlanmadıysa AÇ)", value=False)

    def make_pmap(tc):
        out = {}
        for p in paket["players"].get(tc, []):
            st_tag = f"{p['played_l10']}/10m" if p["played_l10"] >= 3 else "ESKİ"
            lbl = f"{p['name']} (β:{p['beta']:+.1f} | {p['min']:.0f}dk | {st_tag})"
            out[lbl] = p["player_id"]
        return out

    h_pmap, a_pmap = make_pmap(h_code), make_pmap(a_code)
    h_def_l = [l for l, pid in h_pmap.items() if pid in def_h_ids]
    a_def_l = [l for l, pid in a_pmap.items() if pid in def_a_ids]

    ch, ca = st.columns(2)
    h_sel = ch.multiselect(f"{h_code} Taze Eksikler", list(h_pmap.keys()), default=h_def_l)
    a_sel = ca.multiselect(f"{a_code} Taze Eksikler", list(a_pmap.keys()), default=a_def_l)

    an = analyze_match_v3(
        paket, h_code, a_code, v_sp, v_ou, et_d,
        [h_pmap[x] for x in h_sel], [a_pmap[x] for x in a_sel],
        apply_shock_to_market=apply_sh
    )
    if an:
        m1, m2, m3 = st.columns(3)
        m1.metric("Adil Toplam", f"{an['fair_tot']:.1f}", f"Ref: {v_ou or '-'}")
        m2.metric("Adil Ev Farkı", f"{an['fair_mrg']:+.1f}", f"Ref: {-v_sp:+.1f}" if v_sp is not None else "-")
        m3.metric("On/Off Şok", f"{an['net_shock_mrg']:+.1f} sy", f"Top: {an['tot_shock']:+.1f} sy")

        st.divider()
        pazar = st.selectbox("Bahis Dalı Seç (Tek Kaynaklı EV):", [
            "Maç Toplam ÜST", "Maç Toplam ALT",
            "Handikap Ev", "Handikap Dep",
            "İY/MS 1/1 (Ev/Ev)", "İY/MS 2/2 (Dep/Dep)",
            "3. Çeyrek ÜST", "3. Çeyrek ALT",
            "2. Çeyrek ALT", "2. Çeyrek ÜST",
            "1. Yarı ÜST", "1. Yarı ALT",
            "Maç Sonucu 1 (Ev)", "Maç Sonucu 2 (Dep)"
        ])

        c_b, c_id, c_gl = st.columns(3)
        barem = 0.0
        if any(k in pazar for k in ("ÜST", "ALT", "Handikap")):
            if "Maç Toplam" in pazar: db = v_ou or an["fair_tot"]
            elif "1. Yarı" in pazar:  db = an["h1_mean"]
            elif "2. Çeyrek" in pazar: db = an["q_means"]["q2"]
            elif "3. Çeyrek" in pazar: db = an["q_means"]["q3"]
            elif pazar == "Handikap Ev": db = v_sp if v_sp is not None else -round(an["fair_mrg"] * 2) / 2
            else:                        db = -v_sp if v_sp is not None else round(an["fair_mrg"] * 2) / 2
            barem = c_b.number_input("Alınan Barem:", value=float(round(db * 2) / 2), step=0.5)
        else:
            c_b.caption("Barem: Yok")

        def_gl = 1.91
        if pazar == "Maç Sonucu 1 (Ev)" and gl_h_ml: def_gl = gl_h_ml
        elif pazar == "Maç Sonucu 2 (Dep)" and gl_a_ml: def_gl = gl_a_ml

        iddaa_o  = c_id.number_input("İddaa Oranı:", min_value=1.01, max_value=25.0, value=1.64, step=0.02)
        global_o = c_gl.number_input("Global Ref Oran:", min_value=1.01, max_value=25.0, value=float(def_gl), step=0.02)

        prob = market_prob_from_sim(an, pazar, barem)
        adil_o = round(1.0 / max(0.02, prob), 2)
        ev_id_val = prob * iddaa_o - 1.0
        ev_gl_val = prob * global_o - 1.0
        best_ev = max(ev_id_val, ev_gl_val)

        css = "sig-green" if best_ev >= 0.02 else ("sig-gold" if best_ev >= -0.01 else "sig-red")
        etiket = "🟢 POZİTİF EV (+EV)" if best_ev >= 0.02 else ("🟡 BAŞA BAŞ SINIRINDA" if best_ev >= -0.01 else "🔴 NEGATİF EV (PAS GEÇ)")
        st.markdown(
            f"<div class='{css}'><b>{etiket}</b> | Bootstrap/BVN İhtimal: <b>%{prob*100:.1f}</b> (Adil Oran: <b>{adil_o:.2f}</b>)<br>"
            f"🇹🇷 İddaa ({iddaa_o:.2f}) -> EV: <b>{ev_id_val*100:+.1f}%</b> (100 TL -> {prob*iddaa_o*100:.1f} TL)<br>"
            f"🌍 Global ({global_o:.2f}) -> EV: <b>{ev_gl_val*100:+.1f}%</b> (100 TL -> {prob*global_o*100:.1f} TL)</div>",
            unsafe_allow_html=True
        )

        # Doğrulama ayında SABİT 100 TL birim (Claude 4b kuralı!)
        not_txt = st.text_input("Sakatlık / Zamanlama Notu (Opsiyonel):", placeholder="Örn: Yıldız OUT haberi 10 dk önce düştü")
        b1, b2, b3 = st.columns(3)
        if b1.button("💾 100 TL Günlüğe Yaz", use_container_width=True):
            now_iso = datetime.now(TR_TZ).strftime("%Y-%m-%d %H:%M")
            kasa["bahisler"].append({
                "version": APP_VERSION, "tarih": now_iso, "is_placebo": False,
                "tip": "Tekli", "dal": pazar, "mac": f"{h_code}-{a_code}",
                "home": h_code, "away": a_code, "event_id": ev_id,
                "detay": f"{h_code}-{a_code} | {pazar} ({barem if barem else '-'})",
                "barem": barem, "ref_ou": v_ou, "ref_sp": v_sp,
                "ayaklar": [{"event_id": ev_id, "mac": f"{h_code}-{a_code}", "pazar": pazar, "barem": barem}],
                "model_p": round(prob, 4), "ev_iddaa": round(ev_id_val, 4), "ev_global": round(ev_gl_val, 4),
                "iddaa_o": iddaa_o, "global_o": global_o,
                "tutar": 100.0, "durum": "Bekliyor",
                "close_sp": None, "close_ou": None, "clv": None, "ev_close": None, "not": not_txt
            })
            save_kasa(kasa)
            st.success("Sabit 100 TL birimle CLV Günlüğüne eklendi!")

        if b2.button("📁 İddaa Fiyat Arşivle", use_container_width=True):
            kasa["iddaa_arsiv"].append({
                "ts_tr": datetime.now(TR_TZ).strftime("%Y-%m-%d %H:%M"),
                "event_id": ev_id, "mac": f"{h_code}-{a_code}", "pazar": pazar,
                "iddaa_barem": barem, "iddaa_oran": iddaa_o,
                "ref_ou": v_ou, "ref_sp": v_sp, "global_oran": global_o,
                "adil_p": round(prob, 4), "adil_oran": adil_o, "ev_iddaa": round(ev_id_val, 4)
            })
            save_kasa(kasa)
            st.success("İddaa fiyat arşivine zaman damgasıyla kaydedildi! (4. Sekmeden CSV indirilebilir)")

        if b3.button("🎫 Kupona Ekle", use_container_width=True):
            st.session_state.kupon_v3.append({
                "event_id": ev_id, "mac": f"{h_code}-{a_code}", "pazar": pazar, "barem": barem,
                "iddaa_o": iddaa_o, "global_o": global_o, "prob": round(prob, 4)
            })
            st.success("3. Sekmeye eklendi!")

# ==========================================================
# SEKME 3: AKILLI KUPON KONTROL (SADECE +EV AYAKLAR!)
# ==========================================================
with tab3:
    st.markdown("### 🎫 Kupon EV Denetçisi (2'li – 3'lü)")
    st.caption("Altın kural: Zararlı bir ayağı (ör. -EV'li 1.20 favori) kombineye eklemek kârı artırmaz, çarparak eritir.")
    ayaklar = st.session_state.kupon_v3
    if not ayaklar:
        st.info("Kupon boş. 2. Sekmeden sadece `🟢 +EV` çıkmış maçları ekle.")
    else:
        oid, ogl, prb = 1.0, 1.0, 1.0
        bad_leg = False
        maclar = []
        for i, a in enumerate(ayaklar):
            ev_best = max(a["prob"] * a["iddaa_o"] - 1, a["prob"] * a["global_o"] - 1)
            if ev_best < 0.0: bad_leg = True
            oid *= a["iddaa_o"]; ogl *= a["global_o"]; prb *= a["prob"]
            maclar.append(a["mac"])
            ik = "🟢" if ev_best >= 0.02 else ("🟡" if ev_best >= 0 else "🔴")
            c1, c2 = st.columns([5, 1])
            c1.write(f"{ik} **{i+1}. {a['mac']}** — {a['pazar']} ({a['barem'] or '-'}) | İd:`{a['iddaa_o']:.2f}` Gl:`{a['global_o']:.2f}` | `%{a['prob']*100:.1f}`")
            if c2.button("🗑️", key=f"dk_{i}"):
                ayaklar.pop(i); st.rerun()

        st.divider()
        m1, m2, m3 = st.columns(3)
        m1.metric("Toplam Oran (İd/Gl)", f"{oid:.2f} / {ogl:.2f}")
        m2.metric("Gerçek Tutma %", f"%{prb*100:.1f}")
        m3.metric("Kupon EV (İd/Gl)", f"{(prb*oid-1)*100:+.1f}% / {(prb*ogl-1)*100:+.1f}%")

        if bad_leg:
            st.error("🚫 Kuponda tek başına negatif EV'li (🔴) ayak var! Bu ayak tüm kuponun beklenen değerini aşağı çeker.")
        if len(maclar) != len(set(maclar)):
            st.warning("⚠️ Aynı maçtan 2 ayak seçtin — bağımsız çarpım korelasyon nedeniyle yanıltıcıdır.")
        if len(ayaklar) >= 4:
            st.warning("⚠️ 4+ maçlık kombinelerde kasa payı katlanarak büyür.")

        c1, c2 = st.columns(2)
        if c1.button("💾 100 TL Kombine Günlüğe Yaz", use_container_width=True):
            ozet = " + ".join(f"{x['mac']}({x['pazar']})" for x in ayaklar)
            kasa["bahisler"].append({
                "version": APP_VERSION, "tarih": datetime.now(TR_TZ).strftime("%Y-%m-%d %H:%M"),
                "is_placebo": False, "tip": f"{len(ayaklar)}'li Kombine", "dal": f"{len(ayaklar)}'li Kombine",
                "mac": "Kombine", "home": "", "away": "", "event_id": "kombine",
                "detay": ozet, "barem": 0, "ref_ou": None, "ref_sp": None,
                "ayaklar": copy.deepcopy(ayaklar), "model_p": round(prb, 4),
                "ev_iddaa": round(prb*oid-1, 4), "ev_global": round(prb*ogl-1, 4),
                "iddaa_o": round(oid, 2), "global_o": round(ogl, 2),
                "tutar": 100.0, "durum": "Bekliyor",
                "close_sp": None, "close_ou": None, "clv": None, "ev_close": None, "not": ""
            })
            save_kasa(kasa)
            st.session_state.kupon_v3 = []
            st.success("Kombine günlüğe kaydedildi!")
            st.rerun()
        if c2.button("🧹 Temizle", use_container_width=True):
            st.session_state.kupon_v3 = []; st.rerun()

# ==========================================================
# SEKME 4: CLV + PLASEBO + SANAL KASA & İDDAA ARŞİVİ (BÖLÜM 4B)
# ==========================================================
with tab4:
    st.markdown("### 📊 1 Aylık CLV & Plasebo Test Panosu")
    bahisler = kasa["bahisler"]

    c_btn1, c_btn2 = st.columns(2)
    if c_btn1.button("🔄 Sonuç + Kapanış CLV Çek", use_container_width=True):
        res_map = fetch_recent_results()
        upd_res, upd_clv = 0, 0
        for b in bahisler:
            # 1) Sonuçlandırma
            if b["durum"] == "Bekliyor":
                legs = b.get("ayaklar") or []
                if legs:
                    res_list = [eval_leg_result(lg["event_id"], lg["pazar"], lg.get("barem", 0), res_map) for lg in legs]
                    if "Kaybetti" in res_list:
                        b["durum"] = "Kaybetti"; upd_res += 1
                    elif "Bekliyor" not in res_list:
                        b["durum"] = "İade" if all(x == "İade" for x in res_list) else "Kazandı"
                        upd_res += 1
            # 2) Biten tekli maçlar için gerçek ESPN kapanış çizgisi ve CLV çek!
            if b["durum"] != "Bekliyor" and b.get("clv") is None and b.get("event_id") not in (None, "", "manual", "kombine"):
                if b["dal"] in ("Maç Toplam ÜST", "Maç Toplam ALT", "Handikap Ev", "Handikap Dep"):
                    sp_c, ou_c = fetch_closing_odds_core(b["event_id"], b.get("home", ""), b.get("away", ""))
                    if sp_c is not None or ou_c is not None:
                        b["close_sp"], b["close_ou"] = sp_c, ou_c
                        clv_v, ev_c = clv_and_ev_close(b["dal"], b["barem"], b["global_o"], sp_c, ou_c)
                        b["clv"], b["ev_close"] = clv_v, ev_c
                        upd_clv += 1
        save_kasa(kasa)
        st.success(f"✅ {upd_res} kupon sonuçlandı | {upd_clv} maçın gerçek kapanış CLV'si çekildi!")
        st.rerun()

    if c_btn2.button("🎲 Günün Plasebo Bahsini Kaydet", use_container_width=True):
        valid_g = [g for g in games if g["vegas_ou"] is not None and g["vegas_sp"] is not None]
        if not valid_g:
            st.warning("Plasebo için baremli yaklaşan maç yok.")
        else:
            rg = random.choice(valid_g)
            rpaz = random.choice(["Maç Toplam ÜST", "Maç Toplam ALT", "Handikap Ev", "Handikap Dep"])
            rbr = rg["vegas_ou"] if "Toplam" in rpaz else (rg["vegas_sp"] if rpaz == "Handikap Ev" else -rg["vegas_sp"])
            kasa["bahisler"].append({
                "version": APP_VERSION, "tarih": datetime.now(TR_TZ).strftime("%Y-%m-%d %H:%M"),
                "is_placebo": True, "tip": "Plasebo", "dal": rpaz, "mac": f"{rg['home']}-{rg['away']}",
                "home": rg["home"], "away": rg["away"], "event_id": rg["id"],
                "detay": f"[PLASEBO] {rg['home']}-{rg['away']} | {rpaz} ({rbr})",
                "barem": rbr, "ref_ou": rg["vegas_ou"], "ref_sp": rg["vegas_sp"],
                "ayaklar": [{"event_id": rg["id"], "mac": f"{rg['home']}-{rg['away']}", "pazar": rpaz, "barem": rbr}],
                "model_p": 0.50, "ev_iddaa": -0.18, "ev_global": -0.045,
                "iddaa_o": 1.64, "global_o": 1.91, "tutar": 100.0, "durum": "Bekliyor",
                "close_sp": None, "close_ou": None, "clv": None, "ev_close": None, "not": "Rastgele plasebo kontrolü"
            })
            save_kasa(kasa)
            st.info(f"🎲 Plasebo kaydedildi: {rg['home']}-{rg['away']} {rpaz} ({rbr})")
            st.rerun()

    # Gerçek Sinyaller vs Plasebo Ayrımı
    real_b = [b for b in bahisler if not b.get("is_placebo", False)]
    plac_b = [b for b in bahisler if b.get("is_placebo", False)]

    # 1) BİRİNCİL ÖLÇÜT: CLV & t-İSTATİSTİĞİ (Ek E — game_id kümelenmiş!)
    clv_rows = [b for b in real_b if b.get("clv") is not None]
    if clv_rows:
        df_c = pd.DataFrame(clv_rows)
        g_c = df_c.groupby("event_id")[["clv", "ev_close"]].mean()
        mean_clv = float(df_c["clv"].mean())
        mean_evc = float(df_c["ev_close"].mean())
        beat_pct = float((df_c["clv"] > 0).mean() * 100)
        se_clv = float(g_c["clv"].std(ddof=1) / math.sqrt(len(g_c))) if len(g_c) >= 2 else 0.0
        t_clv = (mean_clv / se_clv) if se_clv > 1e-6 else 0.0
        st.markdown("#### 🎯 Birincil Ölçüt: Kapanış Çizgisi Değeri (CLV)")
        c1, c2, c3 = st.columns(3)
        c1.metric("Ort. CLV (Sayı)", f"{mean_clv:+.2f} sy", f"t = {t_clv:+.2f} ({len(df_c)} bahis)")
        c2.metric("Ort. EV_kapanış", f"{mean_evc*100:+.1f}%", f"Geçme: %{beat_pct:.0f}")
        plac_clv = [b["clv"] for b in plac_b if b.get("clv") is not None]
        c3.metric("Plasebo CLV", f"{np.mean(plac_clv):+.2f} sy" if plac_clv else "-", f"{len(plac_clv)} plasebo")
    else:
        st.info("📏 Henüz kapanış CLV'si hesaplanmış bitmiş bahis yok. Bahisler bitince üstteki 'Sonuç + Kapanış CLV Çek' butonuna bas.")

    # 2) İKİNCİL (BETİMLEYİCİ): SANAL KASA (İDDAA vs GLOBAL)
    biten = [b for b in real_b if b["durum"] in ("Kazandı", "Kaybetti")]
    k_id = kasa["baslangic"]
    k_gl = kasa["baslangic"]
    for b in biten:
        if b["durum"] == "Kazandı":
            k_id += b["tutar"] * (b["iddaa_o"] - 1.0)
            k_gl += b["tutar"] * (b["global_o"] - 1.0)
        else:
            k_id -= b["tutar"]
            k_gl -= b["tutar"]
    kaz = sum(1 for b in biten if b["durum"] == "Kazandı")
    m1, m2, m3 = st.columns(3)
    m1.metric("🇹🇷 İddaa Kasa", f"{k_id:,.0f} TL", f"{k_id - kasa['baslangic']:+,.0f} TL")
    m2.metric("🌍 Global Kasa", f"{k_gl:,.0f} TL", f"{k_gl - kasa['baslangic']:+,.0f} TL")
    m3.metric("Tutan / Biten", f"{kaz} / {len(biten)}", f"%{kaz/len(biten)*100:.0f}" if biten else "-")

    if biten:
        hi, hg = [kasa["baslangic"]], [kasa["baslangic"]]
        ci, cg = kasa["baslangic"], kasa["baslangic"]
        for b in biten:
            ci += b["tutar"]*(b["iddaa_o"]-1) if b["durum"]=="Kazandı" else -b["tutar"]
            cg += b["tutar"]*(b["global_o"]-1) if b["durum"]=="Kazandı" else -b["tutar"]
            hi.append(ci); hg.append(cg)
        st.line_chart(pd.DataFrame({"İddaa Kasa": hi, "Global Kasa": hg}))

    # 3) KAYITLI BAHİSLER (Yalnızca eklemeli günlük prensibi)
    st.markdown("#### 📝 Kayıtlı Sinyaller & Plasebo Günlüğü")
    if not bahisler:
        st.info("Günlük boş.")
    else:
        for i in range(len(bahisler) - 1, -1, -1):
            b = bahisler[i]
            ik = "🎲" if b.get("is_placebo") else ("⏳" if b["durum"]=="Bekliyor" else ("✅" if b["durum"]=="Kazandı" else ("🔁" if b["durum"]=="İade" else "❌")))
            clv_s = f" | CLV: `{b['clv']:+.1f} sy`" if b.get("clv") is not None else ""
            with st.container(border=True):
                st.write(f"{ik} **{b['tarih']}** | {b['detay']}")
                st.caption(f"{b['tutar']:.0f} TL | İd:`{b['iddaa_o']:.2f}` Gl:`{b['global_o']:.2f}` | **{b['durum']}**{clv_s}")
                if b["durum"] == "Bekliyor":
                    c1, c2 = st.columns(2)
                    if c1.button("✅ Kazandı", key=f"wv3_{i}"):
                        b["durum"] = "Kazandı"; save_kasa(kasa); st.rerun()
                    if c2.button("❌ Kaybetti", key=f"lv3_{i}"):
                        b["durum"] = "Kaybetti"; save_kasa(kasa); st.rerun()

    st.divider()
    st.markdown("#### 💾 Yedek & İddaa Fiyat Arşivi İndirme")
    st.caption("⚠️ Streamlit Cloud dosya sistemi kalıcı değildir; her gece kayıt girdikten sonra JSON yedeğini telefonuna indir (bir sonraki adımda istersek Google Sheets'e kalıcı bağlarız).")
    d1, d2 = st.columns(2)
    d1.download_button(
        "📥 V3 Günlük Yedeği (JSON)",
        data=json.dumps(kasa, ensure_ascii=False, indent=2),
        file_name="sanal_kasa_v3_yedek.json", use_container_width=True
    )
    arsiv_df = pd.DataFrame(kasa.get("iddaa_arsiv", []))
    d2.download_button(
        f"📊 İddaa Fiyat Arşivi ({len(arsiv_df)} kayıt CSV)",
        data=arsiv_df.to_csv(index=False) if len(arsiv_df) else "ts_tr,mac,pazar,iddaa_barem,iddaa_oran\n",
        file_name="iddaa_fiyat_arsivi.csv", use_container_width=True
    )
    yukle = st.file_uploader("📤 V3 Yedeğini Geri Yükle", type=["json"])
    if yukle is not None:
        try:
            save_kasa(json.load(yukle))
            st.success("Yedek geri yüklendi!"); st.rerun()
        except Exception:
            st.error("Dosya okunamadı.")
