"""Blocos 1–2 do roteiro: posição externa e liquidez em moeda estrangeira.

Pergunta: as reservas cobriam o que o país devia pagar ao exterior no ano
seguinte? E a conta corrente era financiável sem a âncora cambial?

1. Transações correntes, 12 meses, % do PIB (Ipeadata BPAG12_TCPIB12, BPM6) e
   saldo mensal acumulado em 12 meses (US$ bi).
2. Regra de Greenspan-Guidotti (Greenspan, 1999): reservas ≥ dívida externa que
   vence em 12 meses. Os Relatórios Anuais da época não publicam a dívida por
   prazo RESIDUAL; aproximamos as obrigações dos 12 meses seguintes por
       dívida de curto prazo (prazo original ≤ 1 ano) em dezembro de t
     + amortizações de médio e longo prazo efetivamente PAGAS em t+1.
   É uma medida ex post (usa as amortizações realizadas, não as programadas):
   em 1999 as amortizações subiram com a crise. Vale como ordem de grandeza.
3. Dívida externa total / exportações e conta corrente / exportações.

Fontes: dívida, exportações e amortizações transcritas dos Relatórios Anuais do
BCB (referencias/fontes_externo/divida_externa_bp_1994_1999.csv); reservas no
conceito liquidez, dezembro (SGS 3546).
"""
import sys
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
DADOS, SAIDAS = RAIZ / "dados", RAIZ / "saidas"
sys.path.insert(0, str(RAIZ / "src"))
import estilo_am as am  # noqa: E402

ext = pd.read_csv(DADOS / "externo_mensal.csv", index_col=0, parse_dates=True)
res = pd.read_csv(DADOS / "reservas_mensal.csv", index_col=0,
                  parse_dates=True)["reservas_mensal"]
bp = pd.read_csv(RAIZ / "referencias/fontes_externo/divida_externa_bp_1994_1999.csv",
                 comment="#", index_col="ano")

# ---------- 1. conta corrente ----------
cc = pd.DataFrame({"tc_12m_pib": ext["tc_12m_pib"],
                   "tc_12m_usbi": ext["tc_mensal"].rolling(12).sum() / 1000})
cc = cc.loc["1995-12":"2000-12"]
cc.to_csv(SAIDAS / "externo_conta_corrente.csv")

# ---------- 2. Greenspan-Guidotti e indicadores anuais ----------
dez = res[res.index.month == 12]
bp["reservas_dez"] = pd.Series(dez.values, index=dez.index.year).reindex(bp.index)
bp["amort_ano_seguinte"] = bp["amortizacoes_pagas"].shift(-1)
bp["obrigacoes_12m"] = bp["divida_cp"] + bp["amort_ano_seguinte"]
bp["greenspan_guidotti"] = bp["reservas_dez"] / bp["obrigacoes_12m"]
bp["reservas_sobre_cp"] = bp["reservas_dez"] / bp["divida_cp"]
bp["divida_sobre_exportacoes"] = bp["divida_total"] / bp["exportacoes"]
bp["cc_sobre_exportacoes"] = -bp["transacoes_correntes"] / bp["exportacoes"] * 100
bp["cp_no_total_pct"] = bp["divida_cp"] / bp["divida_total"] * 100
tab = bp.round(2)
tab.to_csv(SAIDAS / "externo_indicadores.csv")
pd.set_option("display.width", 220)
print(tab.to_string())

# ---------- figura ----------
fig, (a1, a2) = am.figura(1, 2, figsize=(12, 5))
fig.subplots_adjust(top=0.80, bottom=0.17, wspace=0.28, left=0.06, right=0.97)
a1.plot(cc.index, cc["tc_12m_pib"], color=am.NAVY, lw=2)
a1.axhline(0, color=am.MUTED, lw=0.8)
a1.axvline(pd.Timestamp("1999-01-15"), color=am.RED, lw=1, ls="--")
a1.set_ylim(-5.5, 0.5)
u = cc["tc_12m_pib"].loc[:"1998-12"].idxmin()
am.rotulo_final(a1, u, cc.loc[u, "tc_12m_pib"],
                f"{am.br(cc.loc[u, 'tc_12m_pib'])}% em {u:%m/%Y}", dy=10)
am.subtitulo_eixo(a1, "Transações correntes, 12 meses (% do PIB)")
am.eixo_br(a1, 1)
am.eixo_datas(a1)

anos = [1996, 1997, 1998]
x = range(len(anos))
w = 0.38
a2.bar([i - w / 2 for i in x], bp.loc[anos, "reservas_dez"] / 1000, w,
       color=am.NAVY, label="Reservas (dez.)", zorder=3)
a2.bar([i + w / 2 for i in x], bp.loc[anos, "divida_cp"] / 1000, w,
       color=am.BLUE, label="Dívida de curto prazo (dez.)", zorder=3)
a2.bar([i + w / 2 for i in x], bp.loc[anos, "amort_ano_seguinte"] / 1000, w,
       bottom=bp.loc[anos, "divida_cp"] / 1000, color=am.AMBER,
       label="+ amortizações pagas no ano seguinte", zorder=3)
for i, a in zip(x, anos):
    gg = bp.loc[a, "greenspan_guidotti"]
    topo = max(bp.loc[a, "reservas_dez"], bp.loc[a, "obrigacoes_12m"]) / 1000
    a2.annotate(f"cobertura {am.br(gg, 2)}", (i, topo), xytext=(0, 6),
                textcoords="offset points", ha="center", fontsize=9,
                color=am.INK, fontweight="bold")
a2.set_xticks(list(x), [str(a) for a in anos])
a2.legend(loc="upper left", fontsize=8.5)
am.subtitulo_eixo(a2, "Reservas × obrigações em 12 meses (US$ bi)")
a2.set_ylim(0, 100)

am.titulos(fig, "Em dez/1998, as reservas cobriam só 62% do que vencia no exterior em 12 meses",
           "Déficit externo de 4% do PIB e reservas que não cobriam as obrigações de 12 meses (Greenspan-Guidotti < 1)")
am.rodape(fig, "Fonte: BCB (SGS 3546; Relatórios Anuais 1997-99, quadros de dívida externa e balanço de pagamentos); "
               "Ipeadata (BPAG12_TCPIB12, BPM6).\nObrigações de 12 meses = dívida de curto prazo em dezembro + "
               "amortizações de médio e longo prazo pagas no ano seguinte (medida ex post).")
am.salvar(fig, SAIDAS / "externo_posicao.png")
