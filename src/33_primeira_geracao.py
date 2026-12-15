"""Bloco 4: teste explícito do modelo de 1ª geração (Krugman, 1979; Flood e Garber, 1984).

No modelo de 1ª geração, o déficit é financiado por crédito do banco central.
Com câmbio fixo, a base monetária M = D + S·R não pode crescer além da demanda
por moeda. Por isso o crédito doméstico D vaza para fora como perda de
reservas R, e o ataque vem quando a taxa sombra
    S̃ = (D + S·R_min) / L(i* + μ)
alcança a paridade. O modelo tem três implicações testáveis:

  (a) Monetização: o déficit é financiado com emissão de base, ou seja,
      ΔM/NFSP nominal é grande.
  (b) Compensação (Kouri e Porter, 1974): com câmbio fixo e capital móvel,
      cada real de crédito doméstico sai em reservas,
          ΔNFA_t = a + b·ΔNDA_t + e_t,   b = −1.
      Isto é uma condição necessária do mecanismo, não suficiente: a
      esterilização faz b < 0 também no sentido inverso (reservas → crédito).
      Testamos Granger nas duas direções para separar as duas histórias.
  (c) Taxa sombra: se o crédito doméstico líquido do BC (NDA) é negativo, as
      reservas compram a base inteira. Então S̃ < S para qualquer demanda por
      moeda, e o ataque de 1ª geração não tem fundamento.

NFA = reservas (liquidez, US$) × PTAX de fim de mês; NDA = M0 − NFA. A
definição é aproximada: o ativo externo do balanço do BC não é idêntico às
reservas no conceito liquidez, e o passivo externo do BC não é descontado.

Para comparar, o mesmo exercício com o passivo doméstico AMPLO (base mais
títulos federais em mercado, Calvo, 1998): é aí que está a vulnerabilidade
que os modelos de 2ª e 3ª gerações exploram.

Amostra: jul/1995 a dez/1998 (minibandas até a véspera da banda diagonal).
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import grangercausalitytests

RAIZ = Path(__file__).resolve().parents[1]
DADOS, SAIDAS = RAIZ / "dados", RAIZ / "saidas"
sys.path.insert(0, str(RAIZ / "src"))
import estilo_am as am  # noqa: E402

warnings.filterwarnings("ignore")
INI, FIM = "1995-07", "1998-12"

ext = pd.read_csv(DADOS / "externo_mensal.csv", index_col=0, parse_dates=True)
fis = pd.read_csv(DADOS / "fiscal_mensal.csv", index_col=0, parse_dates=True)
res = pd.read_csv(DADOS / "reservas_mensal.csv", index_col=0,
                  parse_dates=True)["reservas_mensal"]
ptax = pd.read_csv(DADOS / "ptax_diario.csv", index_col=0, parse_dates=True)["ptax"]
comp = pd.read_csv(RAIZ / "referencias/fontes_divida/composicao_indexador_1994_1999.csv",
                   comment="#", index_col="ano")

m = pd.DataFrame({
    "m0": ext["base_monetaria"],
    "reservas_usd": res,
    "ptax_fim": ptax.resample("MS").last(),
    "nfsp_nominal": fis["nominal_gf"],          # R$ mi, + = déficit
    "nfsp_primario": fis["primario_gf"],
}).loc["1994-07":"1999-12"]
m["nfa"] = m["reservas_usd"] * m["ptax_fim"]
m["nda"] = m["m0"] - m["nfa"]
m["cobertura_base"] = m["nfa"] / m["m0"]
m["d_nfa"], m["d_nda"], m["d_m0"] = m["nfa"].diff(), m["nda"].diff(), m["m0"].diff()
m.to_csv(SAIDAS / "g1_balanco_bc.csv")
a = m.loc[INI:FIM].dropna()

linhas = []

# ---------- (a) monetização ----------
for per in [("1995-07", "1996-12"), ("1997-01", "1997-12"), ("1998-01", "1998-12")]:
    x = m.loc[per[0]:per[1]]
    linhas.append({"teste": f"(a) ΔM0 / NFSP nominal GF+BC, {per[0][:7]} a {per[1][:7]} (%)",
                   "valor": round(x["d_m0"].sum() / x["nfsp_nominal"].sum() * 100, 1),
                   "nota": f"ΔM0 = R$ {x['d_m0'].sum() / 1000:.1f} bi; NFSP = R$ "
                           f"{x['nfsp_nominal'].sum() / 1000:.1f} bi"})

# ---------- (b) compensação ----------
X = sm.add_constant(a["d_nda"])
ols = sm.OLS(a["d_nfa"], X).fit(cov_type="HAC", cov_kwds={"maxlags": 6})
b, ep = ols.params["d_nda"], ols.bse["d_nda"]
t_menos1 = (b + 1) / ep
linhas += [
    {"teste": "(b) coeficiente de compensação b (ΔNFA sobre ΔNDA)", "valor": round(b, 3),
     "nota": f"EP HAC = {ep:.3f}; n = {int(ols.nobs)}; R² = {ols.rsquared:.2f}"},
    {"teste": "(b) estatística t de H0: b = −1", "valor": round(t_menos1, 2),
     "nota": "rejeita b = −1 se |t| > 1,96"},
]
g = a[["d_nfa", "d_nda"]] / 1000
for causa, efeito in [("d_nda", "d_nfa"), ("d_nfa", "d_nda")]:
    r = grangercausalitytests(g[[efeito, causa]], maxlag=3)
    p = min(r[k][0]["ssr_ftest"][1] for k in r)
    linhas.append({"teste": f"(b) Granger {causa} → {efeito}, menor p (1 a 3 defasagens)",
                   "valor": round(p, 3), "nota": "H0: não causa"})

# ---------- (c) sinal do crédito doméstico e cobertura ----------
linhas += [
    {"teste": "(c) meses com NDA < 0 (jul/95–dez/98)",
     "valor": int((a["nda"] < 0).sum()), "nota": f"de {len(a)} meses"},
    {"teste": "(c) cobertura da base: reservas em R$ / M0, mínimo",
     "valor": round(a["cobertura_base"].min(), 2),
     "nota": f"em {a['cobertura_base'].idxmin():%m/%Y}"},
    {"teste": "(c) cobertura da base em dez/1998", "valor": round(m.loc["1998-12-01", "cobertura_base"], 2),
     "nota": ""},
]

# ---------- passivo amplo (Calvo) ----------
amplo = []
for ano in range(1995, 1999):
    d = pd.Timestamp(f"{ano}-12-01")
    tit = comp.loc[ano, "total_rs_mi"]
    nfa = m.loc[d, "nfa"]
    amplo.append({"ano": ano, "m0": m.loc[d, "m0"], "titulos_mercado": tit,
                  "titulos_cambio": tit * comp.loc[ano, "cambio"] / 100,
                  "titulos_selic": tit * comp.loc[ano, "selic"] / 100,
                  "reservas_rs": nfa,
                  "cobertura_base": nfa / m.loc[d, "m0"],
                  "cobertura_ampla": nfa / (m.loc[d, "m0"] + tit),
                  "cobertura_cambio_selic": nfa / (tit * (comp.loc[ano, "cambio"]
                                                         + comp.loc[ano, "selic"]) / 100)})
amplo = pd.DataFrame(amplo).set_index("ano").round(2)
amplo.to_csv(SAIDAS / "g1_cobertura_ampla.csv")

tab = pd.DataFrame(linhas)
tab.to_csv(SAIDAS / "g1_testes.csv", index=False)
pd.set_option("display.width", 200, "display.max_colwidth", 90)
print(tab.to_string(index=False))
print(amplo.to_string())

# ---------- figura ----------
fig, (a1, a2) = am.figura(1, 2, figsize=(12, 5))
fig.subplots_adjust(top=0.80, bottom=0.17, wspace=0.28, left=0.07, right=0.97)
z = m.loc["1995-01":"1999-03"]
a1.plot(z.index, z["m0"] / 1000, color=am.NAVY, lw=2, label="Base monetária (M0)")
a1.plot(z.index, z["nfa"] / 1000, color=am.BLUE, lw=2, label="Reservas em R$")
a1.plot(z.index, z["nda"] / 1000, color=am.AMBER, lw=2, label="Crédito doméstico líquido do BC")
a1.axhline(0, color=am.MUTED, lw=0.8)
a1.axvline(pd.Timestamp("1999-01-15"), color=am.RED, lw=1, ls="--")
a1.set_ylim(-65, 125)
a1.legend(loc="upper left", fontsize=8.5, ncol=1)
am.subtitulo_eixo(a1, "Balanço simplificado do BC (R$ bi, fim de mês)")
am.eixo_datas(a1)

anos = amplo.index
x = np.arange(len(anos))
w = 0.38
a2.bar(x - w / 2, amplo["cobertura_base"], w, color=am.NAVY, label="Reservas / base", zorder=3)
a2.bar(x + w / 2, amplo["cobertura_ampla"], w, color=am.AMBER,
       label="Reservas / (base + títulos federais)", zorder=3)
a2.axhline(1, color=am.RED, lw=1, ls="--")
for i, (c1, c2) in enumerate(zip(amplo["cobertura_base"], amplo["cobertura_ampla"])):
    a2.annotate(am.br(c1, 2), (i - w / 2, c1), xytext=(0, 4), textcoords="offset points",
                ha="center", fontsize=8.8, fontweight="bold")
    a2.annotate(am.br(c2, 2), (i + w / 2, c2), xytext=(0, 4), textcoords="offset points",
                ha="center", fontsize=8.8, fontweight="bold")
a2.set_xticks(x, [str(v) for v in anos])
a2.legend(loc="upper right", fontsize=8.5)
am.eixo_br(a2, 1)
am.subtitulo_eixo(a2, "Cobertura em dezembro (vezes)")

am.titulos(fig, "Não faltava reserva para a base monetária: faltava para a dívida pública",
           "As reservas superavam a base: o crédito doméstico do BC era negativo, o que contraria a 1ª geração")
am.rodape(fig, "Fonte: BCB (SGS 1, 3546; Relatórios Anuais 1997-99, composição dos títulos federais fora do BC); "
               "Ipeadata (BM12_M0N12).\nCrédito doméstico líquido = M0 − reservas × PTAX (aproximação: "
               "reservas no conceito liquidez, sem descontar passivos externos do BC).")
am.salvar(fig, SAIDAS / "g1_primeira_geracao.png")
