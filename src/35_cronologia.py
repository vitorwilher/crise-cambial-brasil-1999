"""Bloco 3: cronologia documentada da crise e o que cada evento fez com os mercados.

Eventos em referencias/fontes_fmi/cronologia_eventos.csv (cada um com a fonte:
IEO/FMI 2003, Relatórios Anuais do BCB, memorandos com o FMI).

Para cada evento marcado, a variação de reservas, Selic, EMBI+ e PTAX entre o
último dia útil ANTES do evento e 20 dias úteis depois. É uma descrição, não um
estudo de evento com inferência: as janelas se sobrepõem e o nível de base
(dia anterior) já pode conter antecipação.

Reservas: a série diária (SGS 13621) só começa em set/1998. Antes disso usamos
a mensal (SGS 3546): fim do mês anterior ao evento contra o fim do mês do evento.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
DADOS, SAIDAS = RAIZ / "dados", RAIZ / "saidas"
sys.path.insert(0, str(RAIZ / "src"))
import estilo_am as am  # noqa: E402

ev = pd.read_csv(RAIZ / "referencias/fontes_fmi/cronologia_eventos.csv", comment="#",
                 parse_dates=["data"])
d = pd.read_csv(DADOS / "painel_diario.csv", index_col=0, parse_dates=True)
resm = pd.read_csv(DADOS / "reservas_mensal.csv", index_col=0,
                   parse_dates=True)["reservas_mensal"]

JANELA = 20
linhas = []
for _, e in ev.iterrows():
    antes = d.loc[:e["data"] - pd.Timedelta(days=1)].iloc[-1]
    pos = d.index.searchsorted(e["data"])
    depois_idx = min(pos + JANELA, len(d) - 1)
    depois = d.iloc[depois_idx]
    linha = {"data": e["data"].date(), "evento": e["evento"],
             "selic_antes": antes["selic"], "selic_depois": depois["selic"],
             "embi_antes": antes["embi"], "embi_depois": depois["embi"],
             "ptax_var_pct": (depois["ptax"] / antes["ptax"] - 1) * 100}
    if e["data"] >= pd.Timestamp("1998-09-02") and not np.isnan(antes["reservas"]):
        linha["reservas_var_usbi"] = (depois["reservas"] - antes["reservas"]) / 1000
        linha["reservas_medida"] = "diária, 20 d.u."
    else:
        m0 = resm.loc[(e["data"].to_period("M") - 1).to_timestamp()]
        m1 = resm.loc[e["data"].to_period("M").to_timestamp()]
        linha["reservas_var_usbi"] = (m1 - m0) / 1000
        linha["reservas_medida"] = "mensal, mês do evento"
    linha["fonte"] = e["fonte"]
    linhas.append(linha)
tab = pd.DataFrame(linhas).round(2)
tab.to_csv(SAIDAS / "cronologia_janelas.csv", index=False)
pd.set_option("display.width", 250, "display.max_colwidth", 60)
print(tab.drop(columns="fonte").to_string(index=False))

# ---------- figura: três painéis com os eventos marcados ----------
z = d.loc["1997-07-01":"1999-03-31"]
r = pd.concat([resm.loc["1997-06":"1998-08"], d["reservas"].loc["1998-09-01":"1999-03-31"].dropna()])
fig, axs = am.figura(3, 1, figsize=(11, 9), sharex=True)
fig.subplots_adjust(top=0.88, bottom=0.10, hspace=0.25, left=0.08, right=0.97)
axs[0].plot(r.index, r / 1000, color=am.NAVY, lw=2)
am.subtitulo_eixo(axs[0], "Reservas internacionais, liquidez (US$ bi; mensal até ago/98, diária depois)")
axs[1].plot(z.index, z["selic"], color=am.BLUE, lw=1.6)
am.subtitulo_eixo(axs[1], "Selic efetiva (% a.a.)")
axs[2].plot(z.index, z["embi"], color=am.AMBER, lw=1.6)
am.subtitulo_eixo(axs[2], "EMBI+ Brasil (pontos-base)")
marc = ev[ev["grafico"] == 1]
for ax in axs:
    for _, e in marc.iterrows():
        ax.axvline(e["data"], color=am.RED, lw=0.9, ls="--", alpha=0.8)
axs[0].set_ylim(25, 80)
for _, e in marc[marc["rotulo"].notna()].iterrows():
    # rótulo vertical à esquerda da linha, no alto do painel
    axs[0].annotate(e["rotulo"], (e["data"], 79), xytext=(-3, 0), textcoords="offset points",
                    rotation=90, ha="right", va="top", fontsize=8.3, color=am.RED,
                    fontweight="bold")
for ax in axs:
    am.eixo_br(ax, 0)
am.eixo_datas(axs[2], meses=[1, 4, 7, 10])
am.titulos(fig, "Três choques, três quedas de reservas: a última levou a banda",
           "Ásia (out/97) e Rússia (ago/98) foram contidas com juros; em jan/99 a moratória de Minas antecedeu o fim da banda")
am.rodape(fig, "Fonte: BCB (SGS 1178, 3546, 13621); Ipeadata (JPM366_EMBI366). Datas dos eventos: FMI/IEO (2003), "
               "Apêndice A3.2; BCB, Relatório Anual 1998, cap. V.")
am.salvar(fig, SAIDAS / "cronologia_eventos.png")

# ---------- versão larga (1 × 3) para o slide 16:9 ----------
fig, axs = am.figura(1, 3, figsize=(15, 5.2))
fig.subplots_adjust(top=0.80, bottom=0.12, wspace=0.18, left=0.04, right=0.99)
axs[0].plot(r.index, r / 1000, color=am.NAVY, lw=2)
am.subtitulo_eixo(axs[0], "Reservas, liquidez (US$ bi)")
axs[1].plot(z.index, z["selic"], color=am.BLUE, lw=1.6)
am.subtitulo_eixo(axs[1], "Selic efetiva (% a.a.)")
axs[2].plot(z.index, z["embi"], color=am.AMBER, lw=1.6)
am.subtitulo_eixo(axs[2], "EMBI+ Brasil (pontos-base)")
for ax in axs:
    for _, e in marc.iterrows():
        ax.axvline(e["data"], color=am.RED, lw=0.9, ls="--", alpha=0.8)
    am.eixo_br(ax, 0)
    am.eixo_datas(ax, meses=[1, 7])
axs[0].set_ylim(25, 80)
for _, e in marc[marc["rotulo"].notna()].iterrows():
    axs[0].annotate(e["rotulo"], (e["data"], 79), xytext=(-3, 0), textcoords="offset points",
                    rotation=90, ha="right", va="top", fontsize=8.3, color=am.RED,
                    fontweight="bold")
am.titulos(fig, "Três choques, três quedas de reservas: a última levou a banda",
           "Ásia (out/97) e Rússia (ago/98) foram contidas com juros; em jan/99 a moratória de Minas antecedeu o fim da banda")
am.rodape(fig, "Fonte: BCB (SGS 1178, 3546, 13621); Ipeadata (JPM366_EMBI366). Datas: FMI/IEO (2003), Ap. A3.2; "
               "BCB, Relatório Anual 1998, cap. V.")
am.salvar(fig, SAIDAS / "cronologia_eventos_largo.png")
