"""Tabelas do relatório escrito, geradas dos CSVs de saidas/ (nenhum número digitado à mão).

Grava em relatorio/tabelas/*.md tabelas markdown (pipe tables) que o
relatorio.qmd inclui com {{< include >}}. Números no formato brasileiro.
"""
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
SAIDAS = RAIZ / "saidas"
DEST = RAIZ / "relatorio" / "tabelas"
DEST.mkdir(parents=True, exist_ok=True)


def br(v, casas=1):
    if pd.isna(v):
        return "--"
    if isinstance(v, str):
        return v
    return f"{v:,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def pipe(df: pd.DataFrame, alinhar: str | None = None, larguras: list | None = None) -> str:
    """Pipe table; `larguras` (proporções) vira o número de traços de cada coluna,
    que o pandoc usa como largura relativa quando as células são longas."""
    cols = list(df.columns)
    al = alinhar or ("l" + "r" * (len(cols) - 1))
    larg = larguras or [10] * len(cols)
    sep = ["|:" + "-" * w if a == "l" else "|" + "-" * w + ":" for a, w in zip(al, larg)]
    linhas = ["| " + " | ".join(cols) + " |", "".join(sep) + "|"]
    for _, r in df.iterrows():
        linhas.append("| " + " | ".join(str(x) for x in r.values) + " |")
    return "\n".join(linhas) + "\n"


def grava(nome, texto):
    texto = texto.replace("R$", "R\\$").replace("US$", "US\\$").replace("\\\\$", "\\$")
    (DEST / f"{nome}.md").write_text(texto, encoding="utf-8")
    print(f"{nome}.md")


# ---------- posição externa ----------
e = pd.read_csv(SAIDAS / "externo_indicadores.csv", index_col="ano").loc[1995:1998]
t = pd.DataFrame({
    "Dezembro de": e.index.astype(str),
    "Dívida externa total": [br(v / 1000) for v in e["divida_total"]],
    "Curto prazo": [br(v / 1000) for v in e["divida_cp"]],
    "Amortizações pagas em t+1": [br(v / 1000) for v in e["amort_ano_seguinte"]],
    "Reservas": [br(v / 1000) for v in e["reservas_dez"]],
    "Greenspan-Guidotti": [br(v, 2) for v in e["greenspan_guidotti"]],
    "Dívida / exportações": [br(v, 2) for v in e["divida_sobre_exportacoes"]],
})
grava("tab_externo", pipe(t, None, [11, 13, 11, 16, 10, 13, 13]))

# ---------- cronologia ----------
c = pd.read_csv(SAIDAS / "cronologia_janelas.csv", parse_dates=["data"])
t = pd.DataFrame({
    "Data": c["data"].dt.strftime("%d/%m/%y"),
    "Evento": c["evento"].str.replace(r"(\d)\.(\d)", r"\1,\2", regex=True),
    "Δ reservas (US\\$ bi)": [br(v) for v in c["reservas_var_usbi"]],
    "Selic (% a.a.)": [f"{br(a)} → {br(b)}" for a, b in zip(c["selic_antes"], c["selic_depois"])],
    "EMBI+ (p.b.)": [f"{br(a, 0)} → {br(b, 0)}" for a, b in zip(c["embi_antes"], c["embi_depois"])],
    "Fonte": c["fonte"],
})
grava("tab_cronologia", pipe(t, "llrrrl", [9, 40, 9, 14, 14, 26]))

# ---------- 1ª geração ----------
g = pd.read_csv(SAIDAS / "g1_testes.csv")
g["valor"] = [br(v, 0) if "meses" in s else br(v, 2) if "(%)" not in s else br(v, 1)
              for s, v in zip(g["teste"], g["valor"])]
g["nota"] = g["nota"].fillna("").str.replace(".", ",", regex=False)
g["nota"] = g["nota"].str.replace("|t|", "o módulo de t", regex=False)
g["teste"] = (g["teste"].str.replace("d_nda", "ΔNDA").str.replace("d_nfa", "ΔNFA")
              .str.replace("1995-07 a 1996-12", "jul/95–dez/96").str.replace("1997-01 a 1997-12", "1997")
              .str.replace("1998-01 a 1998-12", "1998"))
g.columns = ["Teste", "Valor", "Nota"]
grava("tab_g1", pipe(g, "lrl", [50, 8, 42]))

a = pd.read_csv(SAIDAS / "g1_cobertura_ampla.csv", index_col="ano")
t = pd.DataFrame({
    "Dezembro de": a.index.astype(str),
    "Base (R\\$ bi)": [br(v / 1000) for v in a["m0"]],
    "Títulos federais em mercado (R\\$ bi)": [br(v / 1000) for v in a["titulos_mercado"]],
    "Reservas (R\\$ bi)": [br(v / 1000) for v in a["reservas_rs"]],
    "Reservas / base": [br(v, 2) for v in a["cobertura_base"]],
    "Reservas / (base + títulos)": [br(v, 2) for v in a["cobertura_ampla"]],
    "Reservas / títulos Selic e câmbio": [br(v, 2) for v in a["cobertura_cambio_selic"]],
})
grava("tab_cobertura", pipe(t, None, [11, 11, 18, 12, 11, 15, 16]))

# ---------- Markov ----------
m = pd.read_csv(SAIDAS / "markov_resultados.csv")
t = pd.DataFrame({
    "Modelo": m["modelo"].str.replace("y_total", "Prêmio total").str.replace("y_cambio", "Prêmio cambial")
              .str.replace("fixa", "(prob. fixas)"),
    "n": m["n"].astype(int).astype(str),
    "log-ver. linear": [br(v) for v in m["llf_linear"]],
    "log-ver. MS": [br(v) for v in m["llf_ms"]],
    "LR": [br(v) for v in m["LR"]],
    "Média calmo / ataque (p.p.)": [f"{br(a)} / {br(b)}" for a, b in zip(m["media_calmo"], m["media_ataque"])],
    "DP calmo / ataque": [f"{br(a, 2)} / {br(b, 2)}" for a, b in zip(m["dp_calmo"], m["dp_ataque"])],
    "Duração calmo / ataque (sem.)": [f"{br(a)} / {br(b)}" if pd.notna(a) else "--"
                                     for a, b in zip(m["dur_calmo"], m["dur_ataque"])],
})
grava("tab_markov", pipe(t, None, [22, 5, 10, 10, 8, 16, 14, 15]))

r = pd.read_csv(SAIDAS / "robustez_markov.csv")
t = pd.DataFrame({
    "Especificação": r["especificação"],
    "n": r["n"].astype(int).astype(str),
    "Regimes": r["k"].astype(int).astype(str),
    "AIC linear / MS": [f"{br(a)} / {br(b)}" for a, b in zip(r["aic_linear"], r["aic_ms"])],
    "BIC linear / MS": [f"{br(a)} / {br(b)}" for a, b in zip(r["bic_linear"], r["bic_ms"])],
    "Médias por regime": r["médias por regime"].str.replace(".", ",", regex=False),
    "P(ataque) dez/98": [br(v, 3) for v in r["prob_ataque_dez98"]],
    "P(ataque) jan/99": [br(v, 3) for v in r["prob_ataque_jan99"]],
})
grava("tab_robustez", pipe(t, None, [26, 5, 7, 15, 15, 16, 9, 9]))

# ---------- custo fiscal dos juros ----------
f = pd.read_csv(SAIDAS / "fiscal_custo_juros.csv", index_col=0)
t = pd.DataFrame({"": ["Inclinação (taxa implícita sobre Selic)", "EP (HAC)", "n",
                       "Custo de +10 p.p. de Selic (% do PIB ao ano)"]})
for col in f.columns:
    t[col] = [br(f.loc["inclinacao", col], 3), br(f.loc["ep_HAC", col], 3),
              br(f.loc["n", col], 0), br(f.loc["custo de +10 p.p. de Selic (% PIB/ano)", col], 2)]
grava("tab_custo_juros", pipe(t))

# ---------- contrafactual ----------
k = pd.read_csv(SAIDAS / "contrafactual_resumo.csv", index_col=0)
t = pd.DataFrame({
    "Cenário": k.index,
    "Dívida/PIB dez/97": [br(v) for v in k["dez/1997"]],
    "dez/98": [br(v) for v in k["dez/1998"]],
    "dez/99": [br(v) for v in k["dez/1999"]],
    "Diferença dez/98 (p.p.)": [br(v) for v in k["dif. dez/1998 (p.p.)"]],
    "Juros 1998 (% PIB)": [br(v, 1) for v in k["juros 1998 (% PIB)"]],
})
grava("tab_contrafactual", pipe(t, None, [40, 11, 9, 9, 13, 13]))

# ---------- controle sintético ----------
s = pd.read_csv(SAIDAS / "sc_resultados.csv")
t = pd.DataFrame({
    "Especificação": s["especificação"],
    "RMSPE pré": [br(v, 2) for v in s["rmspe_pré"]],
    "Gap médio jan/99–dez/00": [br(v, 2) for v in s["gap médio jan/99–dez/00"]],
    "p (permutação)": [br(v, 3) for v in s["p-valor (permutação)"]],
    "Doadores (peso > 5%)": s["doadores com peso > 5%"].fillna("--"),
})
grava("tab_sc", pipe(t, "lrrrl", [34, 9, 12, 10, 35]))
