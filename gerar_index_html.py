"""Gera index.html com respostas + charts a partir do relatorio_dados.json."""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DADOS = json.loads((HERE / "relatorio_dados.json").read_text())
OUT = HERE / "index.html"


def fig(src: str, alt: str, caption: str) -> str:
    return f"""<figure class="chart">
  <img src="{src}" alt="{alt}" loading="lazy">
  <figcaption>{caption}</figcaption>
</figure>"""


def fmt_p(p: float) -> str:
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def main() -> None:
    d = DADOS
    uf = d["uf"]
    a = d["auto_arima"]
    sx = d["sarimax"]
    fc = d["forecast"]
    diag = d["diagnostico"]
    nd = d["ndiffs_estimado"]
    testes = d["testes_estac"]
    contraste = d["contraste"]

    ordem_str = f"({a['p']},{a['d']},{a['q']})({a['P']},{a['D']},{a['Q']})_{a['s']}"

    lb = diag["ljung_box"]
    arch = diag["arch_lm"]
    jb = diag["jarque_bera"]
    h1 = fc["h1"]
    h24 = fc["h24"]
    rr = contraste["Roraima"]
    df_uf = contraste["Distrito Federal"]

    # Respostas verbatim (texto fornecido pelo aluno).
    p1_resposta = """\
<p>Sim para os dois. O gráfico de linha do nível mostra uma tendência crescente clara (média sobe de ~50 em 2004 para ~100 em 2022) e oscilações regulares dentro de cada ano com pico em dezembro (efeito Natal).</p>
<p>A ACF do nível confirma isso: as barras decaem muito lentamente (indicando raiz unitária / tendência) com picos visíveis nos lags 12, 24, 36, 48 indicando sazonalidade anual.</p>
<p>A PACF do nível tem um spike enorme no lag 1 (não-estacionária) e quase nada nos demais, mais um indicador de que precisa diferenciar antes de modelar.</p>
<p>Os testes formais batem: ADF no nível p=0.2111 (ou seja, não rejeita H0 de raiz unitária) e KPSS p=0.0100 (rejeita H0 de estacionariedade).</p>
<p>Conclusão: tem tendência, tem sazonalidade, e os 3 ângulos (linha, ACF, PACF, testes) concordam.</p>"""

    p2_resposta = """\
<p>O AutoARIMA escolheu SARIMA(2,1,1)(0,1,1)_12, ou seja: d = 1 diferença regular e D = 1 diferença sazonal.</p>
<p>Componentes não-sazonais: p = 2 AR, q = 1 MA. Componentes sazonais: P = 0 SAR, Q = 1 SMA. O d=1, D=1 casa exatamente com a estimativa prévia feita por KPSS sucessivo (ndiffs = 1, nsdiffs = 1) e com a varredura ADF: o nível e a série só com diferença sazonal (d12) ainda não passam no KPSS, mas a série diferenciada nos dois níveis (d1+d12) sim (KPSS p=0.1000, ADF p=1.55e-08).</p>
<p>Na ACF/PACF da série já diferenciada, dá pra ver os picos típicos (lag 1 e lag 12 ≈ MA1 + SMA1), mas o AutoARIMA preferiu adicionar p=2 lags AR.</p>
<p>É possível que haja dependência de curto prazo que sobrou após a diferenciação.</p>
<p>AICc = 1446.54, AIC do SARIMAX reestimado = 1372.01.</p>"""

    p3_resposta = """\
<p>Para autocorrelação, sim: Ljung-Box rejeita H0 só se p&lt;0.05, e em todos os horizontes os p-valores estão folgados.</p>
<p>lag 12: p=0.3005, lag 24: p=0.5079, lag 36: p=0.6518. Ou seja, não parece existir autocorrelação remanescente, inclusive nos lags sazonais (12, 24, 36)</p>
<p>ARCH-LM(12) p=0.8925 indica também ausência de clusters de volatilidade. O ACF dos resíduos confirma visualmente: barras todas dentro da banda de 95%.</p>
<p>O ponto fraco é a normalidade: Jarque-Bera p=2.11e-85 rejeita normalidade com sobra; assimetria = -0.81 (cauda esquerda mais pesada.. talvez sejam choques negativos como 2009 e 2020) e curtose excesso = +6.05 (caudas bem mais pesadas que a normal).</p>
<p>Isso aparece no QQ plot com um "S" de extremos saindo da diagonal.</p>
<p>Os IC 80% e 95% do forecast são otimistas nas caudas e eventos extremos (recessão, choque) caem fora do IC com frequência.</p>
<p>Não há padrão sazonal remanescente, mas os outliers das crises empurram a distribuição, o que aparentemente é comum de acontecer.</p>"""

    p4_resposta = """\
<p>Aparentemente sim, o forecast captura a sazonalidade. O último observado (2026-02) foi 89.24 (queda sazonal).</p>
<p>A previsão para h+1 (2026-03) é 99.79 (talvez uma subida pós-Carnaval?)</p>
<p>A previsão reproduz razoalvemente bem o ciclo anual: pico em dezembro (2028-02) e vale em fev/mar, exatamente como o observado.</p>
<p>As bandas se abrem como esperado: amplitude do IC 95% em h+1 = 16.14 contra 40.83 em h+24</p>
<p>Uma razão de ~2.5× (o erro de previsão acumula com o horizonte).</p>
<p>Os IC 80% (mais escuro) ficam dentro do IC 95% (mais claro), e as duas faixas abraçam o pico/vale sazonal previstos.</p>
<p>A ressalva é que, dado o JB rejeitando normalidade, os IC podem subestimar choques extremos.</p>"""

    p5_resposta = """\
<p>Roraima — SARIMA(2,0,1)(0,1,1)_12: o AutoARIMA escolheu d = 0, ou seja, sem diferenciação regular, porque a tendência de Roraima ao longo do período é muito mais fraca / quebrada.</p>
<p>RR é um estado comparativamente pequeno em termos de população, e talvez tenha uma economia menos diversificada e/ou um varejo talvez ,ais sensível a choques locais (logística, isolamento, fronteira venezuelana), o que produz uma série mais estacionária</p>
<p>Distrito Federal — SARIMA(1,1,1)(0,1,2)_12: DF tem a mesma estrutura de diferenciação que SP (d=1, D=1) mas Q = 2, ou seja, dois termos de MA sazonal, com a hipótese de que o varejo do DF seja razoavelmente dominado pelo ciclo do funcionalismo público (13º salário, férias) e o ajuste sazonal precisa de mais lags MA sazonais pra capturar.</p>
<p>De forma geral, esperaria SARIMAs bem diferentes do de SP em: (i) estados do Norte e do Centro-Oeste com economia ligada a commodities (Mato Grosso, Pará), ciclos sazonais ditados pela safra, não pelo Natal; (ii) estados pequenos (AC, AP, RR, TO) com séries mais ruidosas e menos persistência; (iii) economias mais turísticas (Bahia, Ceará, RJ no verão) com sazonalidade de duas pontas (verão + Natal) que pediria modelos com termos sazonais mais ricos.</p>"""

    html = f"""<!doctype html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Lab 1 — SARIMA do varejo (PMC) — {uf}</title>
<style>
:root {{
  --insper-red: #E50505;
  --insper-laranja: #F89D49;
  --insper-creme: #FFCFA2;
  --insper-preto: #000000;
  --bg: #fafafa;
  --fg: #1a1a1a;
  --muted: #555;
  --card: #ffffff;
  --border: #e2e2e2;
}}
* {{ box-sizing: border-box; }}
html, body {{ margin: 0; padding: 0; }}
body {{
  font-family: -apple-system, "Helvetica Neue", Helvetica, Arial, sans-serif;
  font-size: 16px;
  line-height: 1.55;
  color: var(--fg);
  background: var(--bg);
}}
.container {{
  max-width: 1080px;
  margin: 0 auto;
  padding: 32px 24px 80px;
}}
header {{
  border-bottom: 4px solid var(--insper-red);
  margin-bottom: 28px;
  padding-bottom: 12px;
}}
h1 {{ margin: 0 0 4px; font-size: 28px; line-height: 1.2; }}
h1 small {{ font-weight: 400; color: var(--muted); display: block; font-size: 16px; margin-top: 4px; }}
h2 {{
  margin-top: 48px;
  padding-bottom: 6px;
  border-bottom: 2px solid var(--insper-laranja);
  font-size: 22px;
}}
h3 {{ margin-top: 32px; font-size: 18px; color: var(--insper-red); }}
p {{ margin: 0 0 12px; }}
code {{ background: #f1f1f1; padding: 1px 6px; border-radius: 3px; font-size: 0.92em; }}
em {{ color: #333; }}
strong {{ color: #000; }}
table {{
  width: 100%;
  border-collapse: collapse;
  margin: 12px 0 16px;
  font-size: 14px;
}}
th, td {{ padding: 6px 10px; border-bottom: 1px solid var(--border); text-align: left; }}
th {{ background: #f1f1f1; font-weight: 600; }}
.kpi-grid {{
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(180px, 1fr));
  gap: 12px;
  margin: 18px 0;
}}
.kpi {{
  background: var(--card);
  border: 1px solid var(--border);
  border-left: 4px solid var(--insper-red);
  padding: 10px 14px;
  border-radius: 4px;
}}
.kpi .label {{ font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.4px; }}
.kpi .value {{ font-size: 20px; font-weight: 600; }}
.q {{
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 18px 22px;
  margin: 18px 0 28px;
}}
.q .pergunta {{
  font-weight: 600;
  font-size: 17px;
  margin-bottom: 10px;
  color: var(--insper-red);
}}
.charts {{
  display: grid;
  gap: 18px;
  grid-template-columns: 1fr;
  margin: 16px 0 24px;
}}
.charts.duas {{ grid-template-columns: repeat(auto-fit, minmax(440px, 1fr)); }}
figure.chart {{
  margin: 0;
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 8px;
  overflow: hidden;
}}
figure.chart img {{ width: 100%; height: auto; display: block; }}
figure.chart figcaption {{
  font-size: 13px;
  color: var(--muted);
  padding: 6px 4px 0;
  text-align: center;
}}
footer {{
  margin-top: 64px;
  padding-top: 18px;
  border-top: 1px solid var(--border);
  font-size: 13px;
  color: var(--muted);
}}
</style>
</head>
<body>
<div class="container">

<header>
  <h1>Lab 1 — Financial Analytics
    <small>SARIMA do volume do varejo (PMC/IBGE) — UF: <strong>{uf}</strong></small>
  </h1>
</header>

<section>
  <h2>1. Dados &amp; UF escolhida</h2>
  <p><strong>UF:</strong> {uf}</p>

  <div class="kpi-grid">
    <div class="kpi"><div class="label">N obs</div><div class="value">{d['n_obs']}</div></div>
    <div class="kpi"><div class="label">Período</div><div class="value">{d['periodo']['inicio']} → {d['periodo']['fim']}</div></div>
    <div class="kpi"><div class="label">Média</div><div class="value">{d['estatisticas']['media']:.2f}</div></div>
    <div class="kpi"><div class="label">Desvio</div><div class="value">{d['estatisticas']['std']:.2f}</div></div>
    <div class="kpi"><div class="label">Mín / Máx</div><div class="value">{d['estatisticas']['min']:.1f} / {d['estatisticas']['max']:.1f}</div></div>
  </div>
</section>

<section>
  <h2>2. Análise descritiva (linha, ACF, PACF)</h2>
  <div class="charts">
    {fig("figs/pmc_sp_02a_serie.png", "PMC SP nível", "Série bruta (nível). Tendência crescente clara, com vales em 2009 e 2015–16 e quebra forte em 2020 (Covid).")}
  </div>
  <div class="charts duas">
    {fig("figs/pmc_sp_02b_acf.png", "ACF nível", "ACF do nível: decaimento muito lento + picos a cada 12 lags = raiz unitária + sazonalidade anual.")}
    {fig("figs/pmc_sp_02c_pacf.png", "PACF nível", "PACF do nível: spike enorme em lag 1 e quase nada depois — assinatura clássica de não-estacionariedade.")}
  </div>
</section>

<section>
  <h2>3. Decomposição STL</h2>
  <div class="charts duas">
    {fig("figs/pmc_sp_03a_stl_obs.png", "STL observado", "Componente 'observado' do STL — a série original repetida pra comparar com os 3 componentes abaixo.")}
    {fig("figs/pmc_sp_03b_stl_trend.png", "STL tendência", "Tendência: alta firme até 2014, queda em 2015–16 (recessão), recuperação, choque de 2020 e nova subida.")}
    {fig("figs/pmc_sp_03c_stl_seas.png", "STL sazonalidade", "Sazonalidade (período = 12): pico claro em dezembro, vale em fev — efeito Natal/Carnaval.")}
    {fig("figs/pmc_sp_03d_stl_resid.png", "STL resíduo", "Resíduo do STL: parece ruído com outliers nos meses de crise (2009, 2020).")}
  </div>
</section>

<section>
  <h2>4. Diferenciação</h2>
  <div class="charts">
    {fig("figs/pmc_sp_04a_diff_reg.png", "1a diferença regular", "Δ Yₜ — remove tendência. Ainda dá pra ver ondas de 12 meses (sazonalidade não tratada).")}
    {fig("figs/pmc_sp_04b_diff_seas.png", "1a diferença sazonal", "Δ₁₂ Yₜ — remove sazonalidade. Sobra deriva/tendência de longo prazo.")}
    {fig("figs/pmc_sp_04c_diff_reg_seas.png", "Diferença regular + sazonal", "Δ Δ₁₂ Yₜ — remove os dois. Oscila em torno de zero com amplitude estável; estacionária.")}
  </div>
</section>

<section>
  <h2>5. Testes ADF / KPSS &amp; estimativa de ndiffs</h2>
  <table>
    <thead><tr><th>Série</th><th>ADF stat</th><th>ADF p</th><th>Veredito ADF</th><th>KPSS stat</th><th>KPSS p</th><th>Veredito KPSS</th></tr></thead>
    <tbody>
"""

    for nome, label in [("nivel", "Nível"), ("d1", "Δ regular"), ("d12", "Δ sazonal"), ("d1_d12", "Δ regular + sazonal")]:
        t = testes[nome]
        v_adf = "estac." if t["adf_pvalue"] < 0.05 else "n.estac."
        v_kpss = "estac." if t["kpss_pvalue"] >= 0.05 else "n.estac."
        html += (
            f"      <tr><td><strong>{label}</strong></td>"
            f"<td>{t['adf_stat']:+.3f}</td><td>{fmt_p(t['adf_pvalue'])}</td><td>{v_adf}</td>"
            f"<td>{t['kpss_stat']:+.3f}</td><td>{fmt_p(t['kpss_pvalue'])}</td><td>{v_kpss}</td></tr>\n"
        )

    html += f"""    </tbody>
  </table>
  <p>
    Estimativa por KPSS sucessivo (analogia ao <code>pmdarima.ndiffs</code>):
    <strong>d = {nd['d']}</strong> diferença regular e
    <strong>D = {nd['D']}</strong> diferença sazonal, batendo exatamente com o que o
    AutoARIMA escolheu adiante
  </p>

  <h3>ACF / PACF da série diferenciada (Δ Δ₁₂ Yₜ)</h3>
  <div class="charts duas">
    {fig("figs/pmc_sp_06a_acf_diff.png", "ACF diferenciada", "ACF da série já estacionária — usa pra escolher q e Q (componentes MA).")}
    {fig("figs/pmc_sp_06b_pacf_diff.png", "PACF diferenciada", "PACF da série já estacionária — usa pra escolher p e P (componentes AR).")}
  </div>
</section>

<section>
  <h2>6. AutoARIMA(season_length=12)</h2>
  <div class="kpi-grid">
    <div class="kpi"><div class="label">Ordem</div><div class="value">SARIMA{ordem_str}</div></div>
    <div class="kpi"><div class="label">AICc (statsforecast)</div><div class="value">{a['aicc']:.2f}</div></div>
    <div class="kpi"><div class="label">AIC (SARIMAX)</div><div class="value">{sx['aic']:.2f}</div></div>
    <div class="kpi"><div class="label">BIC (SARIMAX)</div><div class="value">{sx['bic']:.2f}</div></div>
    <div class="kpi"><div class="label">log-lik</div><div class="value">{sx['loglik']:.2f}</div></div>
  </div>
</section>

<section>
  <h2>7. Diagnóstico dos resíduos</h2>
  <div class="charts duas">
    {fig("figs/pmc_sp_07a_residuos_tempo.png", "Resíduos no tempo", "Resíduos no tempo — oscilam em torno de zero; outliers visíveis nas crises.")}
    {fig("figs/pmc_sp_07b_residuos_hist.png", "Histograma resíduos", "Histograma vs. normal — caudas pesadas e leve assimetria à esquerda.")}
    {fig("figs/pmc_sp_07c_residuos_qq.png", "Q-Q plot", "Q-Q plot — extremos saem da diagonal (S clássico, caudas pesadas).")}
    {fig("figs/pmc_sp_07d_residuos_acf.png", "ACF resíduos", "ACF dos resíduos — todas as barras dentro da banda 95%, sem padrão sazonal.")}
  </div>
  <table>
    <thead><tr><th>Teste</th><th>stat</th><th>p-valor</th><th>Veredito</th></tr></thead>
    <tbody>
      <tr><td>Ljung-Box (lag 12)</td><td>—</td><td>{fmt_p(lb['12'])}</td><td>{'OK' if lb['12'] >= 0.05 else 'autocorrelação remanescente'}</td></tr>
      <tr><td>Ljung-Box (lag 24)</td><td>—</td><td>{fmt_p(lb['24'])}</td><td>{'OK' if lb['24'] >= 0.05 else 'autocorrelação remanescente'}</td></tr>
      <tr><td>Ljung-Box (lag 36)</td><td>—</td><td>{fmt_p(lb['36'])}</td><td>{'OK' if lb['36'] >= 0.05 else 'autocorrelação remanescente'}</td></tr>
      <tr><td>ARCH-LM(12)</td><td>{arch['stat']:.2f}</td><td>{fmt_p(arch['pvalue'])}</td><td>{'sem heterocedasticidade' if arch['pvalue'] >= 0.05 else 'heterocedasticidade detectada'}</td></tr>
      <tr><td>Jarque-Bera</td><td>{jb['stat']:.1f}</td><td>{fmt_p(jb['pvalue'])}</td><td>{'normal' if jb['pvalue'] >= 0.05 else 'NÃO normal — caudas pesadas'}</td></tr>
    </tbody>
  </table>
</section>

<section>
  <h2>8. Forecast 24 meses (IC 80% e 95%)</h2>
  <div class="charts">
    {fig("figs/pmc_sp_08_forecast_24m.png", "Forecast 24 meses", "Previsão SARIMA 24 meses à frente, com IC 80% (faixa mais escura) e IC 95% (faixa mais clara).")}
  </div>
  <table>
    <thead><tr><th>Horizonte</th><th>Data</th><th>Previsão</th><th>IC 80%</th><th>IC 95%</th><th>Amplitude IC95%</th></tr></thead>
    <tbody>
      <tr>
        <td><strong>h+1</strong></td>
        <td>{h1['data']}</td>
        <td>{h1['media']:.2f}</td>
        <td>[{h1['ic80'][0]:.2f}, {h1['ic80'][1]:.2f}]</td>
        <td>[{h1['ic95'][0]:.2f}, {h1['ic95'][1]:.2f}]</td>
        <td>{fc['amplitude_ic95_h1']:.2f}</td>
      </tr>
      <tr>
        <td><strong>h+24</strong></td>
        <td>{h24['data']}</td>
        <td>{h24['media']:.2f}</td>
        <td>[{h24['ic80'][0]:.2f}, {h24['ic80'][1]:.2f}]</td>
        <td>[{h24['ic95'][0]:.2f}, {h24['ic95'][1]:.2f}]</td>
        <td>{fc['amplitude_ic95_h24']:.2f}</td>
      </tr>
    </tbody>
  </table>
  <p>Razão IC95% h+24 / h+1 ≈ <strong>{(fc['amplitude_ic95_h24']/fc['amplitude_ic95_h1']):.2f}×</strong>
  — incerteza acumula com horizonte, comportamento esperado.</p>
</section>

<section>
  <h2>9. Respostas (análise crítica)</h2>

  <div class="q">
    <div class="pergunta">1. O ACF/PACF da série original sugeriu sazonalidade? E tendência? Bate com o que você viu no gráfico de linha?</div>
    <div>{p1_resposta}</div>
  </div>

  <div class="q">
    <div class="pergunta">2. Quantas diferenças (regular e sazonal) o AutoARIMA aplicou? E os componentes AR/MA? Conseguiu observar isso no ACF/PACF?</div>
    <div>{p2_resposta}</div>
  </div>

  <div class="q">
    <div class="pergunta">3. Os resíduos parecem white noise? Algum padrão remanescente sazonal?</div>
    <div>{p3_resposta}</div>
  </div>

  <div class="q">
    <div class="pergunta">4. A previsão pareceu razoável visualmente (captura a sazonalidade, fica bem ancorada no histórico, intervalos abrem muito com o horizonte)?</div>
    <div>{p4_resposta}</div>
  </div>

  <div class="q">
    <div class="pergunta">5. Que outras UFs você imagina que dariam um SARIMA bem diferente do seu (e por quê)? Pense em estados de regiões diferentes, com perfil econômico distinto.</div>
    <div>{p5_resposta}</div>
  </div>
</section>

<footer>
  <p>Lab 1 — Financial Analytics · Insper · André Katsurada · gerado a partir de
    <code>pmc_uf_analysis.py</code> (statsforecast.AutoARIMA + statsmodels.SARIMAX).</p>
</footer>

</div>
</body>
</html>
"""

    OUT.write_text(html, encoding="utf-8")
    print(f"Gravado: {OUT}  ({len(html):,} bytes)")


if __name__ == "__main__":
    main()
