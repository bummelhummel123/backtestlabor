# Backtest-Labor: Live-App mit Streamlit
# Nur Simulation / Paper Trading. Keine Anlageberatung, keine Gewinngarantie.

import itertools
import urllib.parse

import feedparser
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="Backtest-Labor", page_icon="📈", layout="wide")

SYMBOLE = {"Gold": "GC=F", "Bitcoin": "BTC-USD"}
HANDELSTAGE = {"Gold": 252, "Bitcoin": 365}  # für die Sharpe-Ratio

# ---------------------------------------------------------------- Einstellungen
st.sidebar.header("Einstellungen")
start_jahr = st.sidebar.slider("Kursdaten ab Jahr", 2015, 2023, 2018)
gebuehr_pct = st.sidebar.number_input("Gebühr pro Positionswechsel (%)", 0.0, 1.0, 0.1, 0.05)
train_pct = st.sidebar.slider("Anteil Trainingsdaten (%)", 50, 90, 70)
min_trades = st.sidebar.slider("Mindestanzahl Trades im Training", 1, 20, 5)
startkapital = st.sidebar.number_input("Virtuelles Startkapital", 1000, 1_000_000, 10_000, 1000)
st.sidebar.caption("Der Bot wählt die Strategie nur anhand der Trainingsdaten. "
                   "Danach wird sie auf den unbekannten Testdaten geprüft.")

START = f"{start_jahr}-01-01"
GEBUEHR = gebuehr_pct / 100
TRAIN_ANTEIL = train_pct / 100


# ---------------------------------------------------------------- Daten
@st.cache_data(ttl=3600, show_spinner=False)
def lade_daten(symbol, start):
    df = yf.download(symbol, start=start, auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df[["Close"]].dropna()


# ---------------------------------------------------------------- Strategien (1 = long, 0 = Cash)
def sig_ma(c, kurz, lang):
    return (c.rolling(kurz).mean() > c.rolling(lang).mean()).astype(float)


def sig_breakout(c, n, m):
    hoch = c.rolling(n).max().shift(1)
    tief = c.rolling(m).min().shift(1)
    s = pd.Series(np.nan, index=c.index)
    s[c > hoch] = 1
    s[c < tief] = 0
    return s.ffill().fillna(0)


def sig_rsi(c, periode, low):
    d = c.diff()
    hoch = d.clip(lower=0).rolling(periode).mean()
    runter = (-d.clip(upper=0)).rolling(periode).mean()
    rsi = 100 - 100 / (1 + hoch / runter)
    s = pd.Series(np.nan, index=c.index)
    s[rsi < low] = 1
    s[rsi > 50] = 0
    return s.ffill().fillna(0)


def alle_strategien():
    for kurz, lang in itertools.product([10, 20, 30], [50, 100, 200]):
        yield f"MA-Crossover {kurz}/{lang}", lambda c, k=kurz, l=lang: sig_ma(c, k, l)
    for n, m in itertools.product([20, 55, 100], [10, 20]):
        yield f"Breakout {n}/{m}", lambda c, n=n, m=m: sig_breakout(c, n, m)
    for p, low in itertools.product([7, 14], [25, 30, 35]):
        yield f"RSI {p} unter {low}", lambda c, p=p, l=low: sig_rsi(c, p, l)


# ---------------------------------------------------------------- Backtest
def lauf(df, signal, gebuehr):
    ret = df["Close"].pct_change()
    pos = signal.shift(1).fillna(0)  # Position erst am nächsten Tag, kein Blick in die Zukunft
    kosten = pos.diff().abs().fillna(0) * gebuehr
    strat = pos * ret - kosten
    return pd.DataFrame({"ret": ret, "pos": pos, "strat": strat}).dropna()


def metriken(d, tage):
    r = d["strat"]
    equity = (1 + r).cumprod()
    return {
        "Rendite": equity.iloc[-1] - 1,
        "Drawdown": (equity / equity.cummax() - 1).min(),
        "Sharpe": r.mean() / r.std() * np.sqrt(tage) if r.std() > 0 else 0.0,
        "Trades": int((d["pos"].diff().abs() > 0).sum() // 2),
        "BuyHold": (1 + d["ret"]).prod() - 1,
    }


@st.cache_data(ttl=3600, show_spinner=False)
def auswerten(name, symbol, start, gebuehr, train_anteil, min_trades, startkapital):
    daten = lade_daten(symbol, start)
    if len(daten) < 400:
        return None
    tage = HANDELSTAGE[name]
    signale, zeilen = {}, []
    for sname, fn in alle_strategien():
        sig = fn(daten["Close"])
        signale[sname] = sig
        d = lauf(daten, sig, gebuehr)
        train = d.iloc[: int(len(d) * train_anteil)]
        m = metriken(train, tage)
        if m["Trades"] >= min_trades:
            zeilen.append({"Strategie": sname, **m})
    if not zeilen:
        return None
    tabelle = pd.DataFrame(zeilen).sort_values("Sharpe", ascending=False).reset_index(drop=True)
    beste = tabelle.loc[0, "Strategie"]
    d = lauf(daten, signale[beste], gebuehr)
    k = int(len(d) * train_anteil)
    train, test = d.iloc[:k], d.iloc[k:]
    konto = pd.DataFrame({
        "Strategie": startkapital * (1 + test["strat"]).cumprod(),
        "Halten (Buy & Hold)": startkapital * (1 + test["ret"]).cumprod(),
    })
    return {
        "tabelle": tabelle, "beste": beste, "tage": len(daten),
        "train": metriken(train, tage), "test": metriken(test, tage),
        "konto": konto, "signal": "Long (im Markt)" if signale[beste].iloc[-1] == 1 else "Cash (draußen)",
        "letzter_kurs": float(daten["Close"].iloc[-1]), "letztes_datum": daten.index[-1].strftime("%d.%m.%Y"),
    }


# ---------------------------------------------------------------- News
THEMEN = {
    "Trump / US-Politik": "Trump Zölle OR Fed OR Zinsentscheidung",
    "Iran / Nahost": "Iran Krieg OR Nahost OR Hormus",
    "Gold": "Goldpreis OR Gold Notenbanken",
    "Bitcoin": "Bitcoin Kurs OR Bitcoin ETF",
}
SCHLAGWOERTER = ["zölle", "sanktionen", "angriff", "zinsentscheidung", "zinsen", "notenbank",
                 "fed", "eskalation", "verbot", "etf", "rekord", "crash", "einbruch"]


@st.cache_data(ttl=600, show_spinner=False)
def hole_news(suche, anzahl=8):
    url = ("https://news.google.com/rss/search?q=" + urllib.parse.quote(suche + " when:1d")
           + "&hl=de&gl=DE&ceid=DE:de")
    eintraege = feedparser.parse(url).entries[:anzahl]
    return [{"titel": e.get("title", ""), "link": e.get("link", ""), "datum": e.get("published", "")}
            for e in eintraege]


# ---------------------------------------------------------------- Darstellung
def pct(v, vorzeichen=False):
    s = f"{v * 100:+.1f} %" if vorzeichen else f"{v * 100:.1f} %"
    return s.replace(".", ",")


def zeige_asset(name, e):
    t, s = e["train"], e["test"]
    st.subheader(f"{name}: {e['beste']}")
    st.caption(f"{e['tage']} Handelstage · letzter Kurs {e['letzter_kurs']:,.2f} am {e['letztes_datum']} · "
               f"Signal für den nächsten Handelstag: **{e['signal']}**")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rendite im Test", pct(s["Rendite"], True), f"Halten: {pct(s['BuyHold'], True)}", delta_color="off")
    c2.metric("Größter Rückschlag (Test)", pct(s["Drawdown"]))
    c3.metric("Sharpe-Ratio (Test)", f"{s['Sharpe']:.2f}".replace(".", ","), f"Training: {t['Sharpe']:.2f}".replace(".", ","), delta_color="off")
    c4.metric("Trades im Test", s["Trades"])
    if s["Trades"] < 5:
        st.warning(f"Nur {s['Trades']} Trade im Testzeitraum. Das ist zu wenig, um daraus etwas zu schließen.")
    if s["Sharpe"] < t["Sharpe"] * 0.5:
        st.warning("Die Sharpe-Ratio bricht im Test deutlich ein. Das ist ein typisches Zeichen für Overfitting.")

    links, rechts = st.columns(2)
    with links:
        st.markdown("**Training gegen Test**")
        vergleich = pd.DataFrame({
            "Training": [pct(t["Rendite"], True), pct(t["BuyHold"], True), pct(t["Drawdown"]), f"{t['Sharpe']:.2f}", t["Trades"]],
            "Test": [pct(s["Rendite"], True), pct(s["BuyHold"], True), pct(s["Drawdown"]), f"{s['Sharpe']:.2f}", s["Trades"]],
        }, index=["Rendite", "Halten im selben Zeitraum", "Größter Rückschlag", "Sharpe-Ratio", "Trades"]).astype(str)
        st.table(vergleich)
    with rechts:
        st.markdown("**Paper-Konto im Testzeitraum**")
        st.line_chart(e["konto"])
        st.caption(f"Start {startkapital:,.0f} → Strategie {e['konto']['Strategie'].iloc[-1]:,.0f} "
                   f"· Halten {e['konto']['Halten (Buy & Hold)'].iloc[-1]:,.0f}")

    st.markdown("**Top 5 im Training (so hat der Bot gewählt)**")
    top = e["tabelle"].head(5).copy()
    for spalte in ["Rendite", "Drawdown", "BuyHold"]:
        top[spalte] = top[spalte].map(pct)
    top["Sharpe"] = top["Sharpe"].map(lambda v: f"{v:.2f}")
    st.dataframe(top[["Strategie", "Rendite", "Drawdown", "Sharpe", "Trades"]], hide_index=True, width="stretch")


st.title("Backtest-Labor")
st.caption("Paper Trading für Gold und Bitcoin. Nur Simulation, keine Anlageberatung, keine Gewinngarantie.")

ergebnisse = {}
with st.spinner("Lade Kurse und rechne den Backtest ..."):
    for n, sym in SYMBOLE.items():
        try:
            ergebnisse[n] = auswerten(n, sym, START, GEBUEHR, TRAIN_ANTEIL, min_trades, startkapital)
        except Exception as fehler:
            ergebnisse[n] = None
            st.error(f"{n}: Kurse konnten nicht geladen werden ({fehler}).")

tab_uebersicht, tab_gold, tab_btc, tab_news = st.tabs(["Übersicht", "Gold", "Bitcoin", "News"])

with tab_uebersicht:
    st.markdown("**Ergebnis auf unbekannten Testdaten**")
    spalten = st.columns(2)
    for spalte, (n, e) in zip(spalten, ergebnisse.items()):
        with spalte:
            if e is None:
                st.info(f"{n}: Keine Auswertung möglich. Senke in der Seitenleiste die Mindestanzahl Trades.")
                continue
            s = e["test"]
            st.subheader(n)
            st.caption(f"Strategie: {e['beste']}")
            st.metric("Rendite im Test", pct(s["Rendite"], True), f"Halten: {pct(s['BuyHold'], True)}", delta_color="off")
            st.write(f"Signal für den nächsten Handelstag: **{e['signal']}**")
            st.write(f"Paper-Konto: {startkapital:,.0f} → {e['konto']['Strategie'].iloc[-1]:,.0f} "
                     f"(Halten: {e['konto']['Halten (Buy & Hold)'].iloc[-1]:,.0f})")
            if s["Trades"] < 5:
                st.warning(f"Nur {s['Trades']} Trade im Test.")
    st.divider()
    st.markdown("**Reality-Check: Sharpe-Ratio im Training gegen Test**")
    zeilen = {n: {"Training": e["train"]["Sharpe"], "Test": e["test"]["Sharpe"]} for n, e in ergebnisse.items() if e}
    if zeilen:
        st.bar_chart(pd.DataFrame(zeilen).T)
        st.caption("Sinkt der Test-Balken deutlich unter den Trainings-Balken, passt die Strategie vor allem zur Vergangenheit.")

with tab_gold:
    if ergebnisse.get("Gold"):
        zeige_asset("Gold", ergebnisse["Gold"])
    else:
        st.info("Keine Auswertung für Gold möglich.")

with tab_btc:
    if ergebnisse.get("Bitcoin"):
        zeige_asset("Bitcoin", ergebnisse["Bitcoin"])
    else:
        st.info("Keine Auswertung für Bitcoin möglich.")

with tab_news:
    st.caption("Meldungen der letzten 24 Stunden. Ein Ausrufezeichen markiert Schlagwörter, die oft Märkte bewegen. "
               "Das ist ein Radar für dich und noch kein Signal für den Bot.")
    for thema, suche in THEMEN.items():
        st.subheader(thema)
        try:
            meldungen = hole_news(suche)
        except Exception:
            meldungen = []
        if not meldungen:
            st.write("Keine Meldungen gefunden.")
        for m in meldungen:
            marke = "❗ " if any(w in m["titel"].lower() for w in SCHLAGWOERTER) else ""
            titel = m["titel"].replace("[", "(").replace("]", ")")
            st.markdown(f"{marke}[{titel}]({m['link']})  \n<small>{m['datum']}</small>", unsafe_allow_html=True)
