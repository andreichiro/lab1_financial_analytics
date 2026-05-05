# Lab 1 — Financial Analytics

Pipeline SARIMA do volume do varejo (PMC/IBGE) para uma UF.

**Aluno:** André Katsurada
**UF analisada:** São Paulo
**Relatório online:** [https://andreichiro.github.io/lab1_financial_analytics/](https://andreichiro.github.io/lab1_financial_analytics/)

## Conteúdo

- `pmc_uf_analysis.py` — pipeline completo: leitura → análise descritiva → testes →
  AutoARIMA → diagnóstico → forecast 24m com IC 80% e 95%; grava `relatorio_dados.json` + PNGs em `figs/`.
- `index.qmd` — fonte Quarto do relatório (YAML + CSS + partials HTML + chunk Python).
- `report_from_json.py` — gera só o fragmento HTML a partir do JSON (`html_report_fragment`); o Quarto chama-no a partir do chunk em `index.qmd`.
- `assets/lab1.css` — tema Insper (mesmo visual do relatório anterior).
- `partials/` — fragmentos opcionais injetados no `<head>` / após `<body>` (Quarto).
- `index.html` — gerado por `quarto render index.qmd` (commit à parte se usar GitHub Pages).
- `figs/` — charts gerados pelo pipeline (PNG), **versionadas no git** para o site em GitHub Pages.
- `pmc_volume_uf.csv` — dados de entrada (snapshot do release oficial).
- `relatorio_dados.json` — números do fit (consumido pelo relatório).

## Dependências CLI

É obrigatório ter [Quarto instalado](https://quarto.org/docs/get-started/) (`quarto render`). O engine Jupyter usa o ambiente criado pelo `uv`; em `dependency-groups.dev` estão `ipykernel` e `ipython`.

## Reproduzir

```bash
cd financial_analytics/Lab1
uv sync --group dev
uv run python pmc_uf_analysis.py   # JSON + charts
quarto render index.qmd            # index.html ao lado do .qmd
```

Para rodar com outra UF, edite a constante `UF_ESCOLHIDA` no topo de
`pmc_uf_analysis.py`.

## Fonte dos dados

PMC (Pesquisa Mensal de Comércio) do IBGE, índice de volume mensal por UF
(base = 2022 = 100). Snapshot: <https://github.com/padsInsper/202632-fa/releases/download/data/pmc_volume_uf.csv>.

## Resultado resumido (São Paulo)

- AutoARIMA(season_length=12) → **SARIMA(2,1,1)(0,1,1)₁₂**
- AICc = 1446.54 (statsforecast); AIC = 1372.01 (SARIMAX reestimado)
- Resíduos: Ljung-Box(36) p = 0.65 ✓, ARCH-LM p = 0.89 ✓, Jarque-Bera rejeita normalidade (caudas pesadas das crises de 2009/2020)
- Forecast h+1 (mar/2026) = 99.79 [IC95: 91.72, 107.86]; h+24 (fev/2028) = 90.09 [IC95: 69.67, 110.50]
