"""
Lab 1 - Financial Analytics

Aluno: André Katsurada

Análise SARIMA do volume de vendas do varejo (PMC/IBGE) por UF.

Dados: https://github.com/padsInsper/202632-fa/releases/download/data/pmc_volume_uf.csv
       (PMC = Pesquisa Mensal de Comércio do IBGE; índice de volume mensal por UF)

UF escolhida: São Paulo

Pipeline (mesmo do enunciado):
    1. Carrega volume_idx mensal da UF.
    2. Análise descritiva (linha, ACF, PACF) e diagnóstico de tendência/sazonalidade.
    3. Diferenciação regular e sazonal.
    4. Testes ADF + KPSS e estimativa de ndiffs (regular e sazonal).
    5. Ajuste SARIMA via AutoARIMA(season_length=12).
    6. Diagnóstico dos resíduos (Ljung-Box, ARCH-LM, Jarque-Bera, Q-Q, ACF).
    7. Previsão 24 meses com IC 80% e 95%.

Saídas: figuras em ./figs/ (prefixadas pmc_) + relatorio_dados.json com os
        números usados para alimentar o index.html.
"""

from __future__ import annotations

import json
import logging
import warnings
from importlib.util import find_spec
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.graphics.gofplots import qqplot
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tools.sm_exceptions import (
    ConvergenceWarning,
    InterpolationWarning,
    ValueWarning,
)
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller, kpss

# silenciar warnings esperados (ver lab1_timeseries_stuff.py)
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=InterpolationWarning)
warnings.filterwarnings("ignore", category=ValueWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning, module="statsmodels")

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


# Cores Insper oficiais (Pantone 2034 C + secundárias)
INSPER_RED = "#E50505"
INSPER_LARANJA = "#F89D49"
INSPER_CREME = "#FFCFA2"
INSPER_PRETO = "#000000"


HERE = Path(__file__).resolve().parent
DATA_FILE = HERE / "pmc_volume_uf.csv"
FIGS_DIR = HERE / "figs"
FIGS_DIR.mkdir(exist_ok=True)
RELATORIO_JSON = HERE / "relatorio_dados.json"

UF_ESCOLHIDA = "São Paulo"
UFS_CONTRASTE = ["Roraima", "Distrito Federal"]


def setup_plotting() -> None:
    try:
        import seaborn as sns

        sns.set_theme(
            style="whitegrid",
            context="notebook",
            palette="muted",
            font_scale=1.0,
            rc={
                "figure.figsize": (12, 4.5),
                "axes.spines.top": False,
                "axes.spines.right": False,
                "axes.titleweight": "bold",
            },
        )
    except ImportError:
        plt.rcParams.update(
            {
                "figure.figsize": (12, 4.5),
                "axes.spines.top": False,
                "axes.spines.right": False,
                "font.size": 11,
            }
        )


def header(titulo: str, char: str = "=", width: int = 72) -> None:
    logger.info("")
    logger.info(char * width)
    logger.info(titulo)
    logger.info(char * width)


def salvar_figura(
    fig: plt.Figure, nome_arquivo: str, autofmt_xdate: bool = False
) -> None:
    if autofmt_xdate:
        fig.autofmt_xdate()
    caminho = FIGS_DIR / nome_arquivo
    fig.savefig(caminho, dpi=130, bbox_inches="tight", pad_inches=0.4, facecolor="white")
    plt.close(fig)
    logger.info(f"        => salvo em figs/{nome_arquivo}")


def carregar_serie(uf: str) -> pd.Series:
    """Lê o CSV PMC e devolve a série mensal de volume_idx para a UF."""
    df = pd.read_csv(DATA_FILE, parse_dates=["data"])
    sub = df[df["uf"] == uf].sort_values("data")
    if sub.empty:
        raise ValueError(f"UF não encontrada: {uf}")
    s = pd.Series(sub["volume_idx"].astype(float).values, index=pd.DatetimeIndex(sub["data"]))
    s = s.asfreq("MS")
    n_buracos = int(s.isna().sum())
    if n_buracos > 0:
        warnings.warn(
            f"[carregar_serie] {n_buracos} faltante(s) em '{uf}' preenchido(s) por interpolação linear",
            UserWarning,
            stacklevel=2,
        )
        s = s.interpolate()
    s.name = f"pmc_{uf.lower().replace(' ', '_')}"
    return s


def chart_serie(serie: pd.Series, titulo: str, nome_arquivo: str) -> None:
    fig, ax = plt.subplots(figsize=(13, 5.5))
    ax.plot(serie, color=INSPER_RED, lw=1.2)
    ax.axhline(serie.mean(), color=INSPER_PRETO, ls="--", alpha=0.6, label=f"média = {serie.mean():.2f}")
    ax.set_title(titulo, fontweight="bold", pad=14)
    ax.set_xlabel("Tempo", labelpad=10)
    ax.set_ylabel("Índice de volume PMC (base = 2022 = 100)", labelpad=10)
    ax.legend(loc="best", frameon=False)
    salvar_figura(fig, nome_arquivo, autofmt_xdate=True)


def chart_acf(serie: pd.Series, titulo: str, nome_arquivo: str, lags: int = 48) -> None:
    fig, ax = plt.subplots(figsize=(13, 5.5))
    plot_acf(
        serie.dropna(),
        lags=lags,
        zero=False,
        ax=ax,
        color=INSPER_PRETO,
        vlines_kwargs={"colors": INSPER_PRETO},
    )
    ax.set_title(f"ACF — {titulo}", fontweight="bold", pad=14)
    ax.set_xlabel("Lag (meses)", labelpad=10)
    ax.set_ylabel("Autocorrelação", labelpad=10)
    salvar_figura(fig, nome_arquivo)


def chart_pacf(serie: pd.Series, titulo: str, nome_arquivo: str, lags: int = 48) -> None:
    fig, ax = plt.subplots(figsize=(13, 5.5))
    plot_pacf(
        serie.dropna(),
        lags=lags,
        zero=False,
        method="ywm",
        ax=ax,
        color=INSPER_PRETO,
        vlines_kwargs={"colors": INSPER_PRETO},
    )
    ax.set_title(f"PACF — {titulo}", fontweight="bold", pad=14)
    ax.set_xlabel("Lag (meses)", labelpad=10)
    ax.set_ylabel("Autocorrelação parcial", labelpad=10)
    salvar_figura(fig, nome_arquivo)


def chart_serie_diff(serie_d: pd.Series, label: str, descricao: str, nome_arquivo: str) -> None:
    fig, ax = plt.subplots(figsize=(13, 5.0))
    ax.plot(serie_d, color=INSPER_LARANJA, lw=1.1)
    ax.axhline(0, color="gray", ls="--", alpha=0.5)
    ax.set_title(f"{label}   —   {descricao}", fontweight="bold", pad=14)
    ax.set_xlabel("Tempo", labelpad=10)
    ax.set_ylabel("Variação", labelpad=10)
    salvar_figura(fig, nome_arquivo, autofmt_xdate=True)


def chart_componente_stl(componente: pd.Series, nome: str, cor: str, nome_arquivo: str, centrar: bool = False) -> None:
    fig, ax = plt.subplots(figsize=(13, 4.5))
    ax.plot(componente, color=cor, lw=1.1)
    if centrar:
        ax.axhline(0, color="gray", ls="--", alpha=0.5)
    ax.set_title(nome, fontweight="bold", pad=14)
    ax.set_xlabel("Tempo", labelpad=10)
    ax.set_ylabel(nome, labelpad=10)
    salvar_figura(fig, nome_arquivo, autofmt_xdate=True)


def teste_adf(serie: pd.Series) -> tuple[float, float]:
    res = adfuller(serie.dropna(), autolag="AIC")
    return float(res[0]), float(res[1])


def teste_kpss(serie: pd.Series) -> tuple[float, float]:
    res = kpss(serie.dropna(), regression="c", nlags="auto")
    return float(res[0]), float(res[1])


def estimar_ndiffs(serie: pd.Series, max_d: int = 2, alpha: float = 0.05) -> int:
    """Estima nº de diferenças regulares (KPSS-based, à la pmdarima.ndiffs).

    Aplica diferenças sucessivas; para na 1a vez que KPSS NÃO rejeita H0
    (estacionária). Retorna 0 se a série já é estacionária.
    """
    s = serie.dropna().copy()
    for d in range(max_d + 1):
        try:
            _, p = teste_kpss(s)
        except Exception:
            return d
        if p >= alpha:
            return d
        s = s.diff().dropna()
    return max_d


def estimar_nsdiffs(serie: pd.Series, season: int = 12, max_D: int = 1, alpha: float = 0.05) -> int:
    """Estima nº de diferenças sazonais (heurística simples: testa
    estacionariedade de Y_t - Y_{t-s} via KPSS).
    """
    s = serie.dropna().copy()
    for D in range(max_D + 1):
        if len(s) < 3 * season:
            return D
        try:
            _, p = teste_kpss(s)
        except Exception:
            return D
        if p >= alpha:
            return D
        s = s.diff(season).dropna()
    return max_D


def chart_residuos_tempo(resid: pd.Series, nome_arquivo: str) -> None:
    fig, ax = plt.subplots(figsize=(13, 5.0))
    ax.plot(resid, color=INSPER_RED, lw=0.9)
    ax.axhline(0, color="gray", ls="--", alpha=0.5)
    ax.set_title("Resíduos no tempo", fontweight="bold", pad=14)
    ax.set_xlabel("Tempo", labelpad=10)
    ax.set_ylabel("Resíduo", labelpad=10)
    salvar_figura(fig, nome_arquivo, autofmt_xdate=True)


def chart_residuos_hist(resid: pd.Series, nome_arquivo: str) -> None:
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.hist(resid, bins=30, density=True, color=INSPER_LARANJA, edgecolor=INSPER_PRETO, alpha=0.7, label="Resíduos")
    x = np.linspace(resid.min(), resid.max(), 200)
    ax.plot(x, stats.norm.pdf(x, resid.mean(), resid.std()), color=INSPER_RED, lw=2, label="Normal teórica")
    ax.set_title("Histograma dos resíduos vs. normal", fontweight="bold", pad=14)
    ax.set_xlabel("Valor do resíduo", labelpad=10)
    ax.set_ylabel("Densidade", labelpad=10)
    ax.legend(frameon=False)
    salvar_figura(fig, nome_arquivo)


def chart_residuos_qq(resid: pd.Series, nome_arquivo: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 7))
    qqplot(resid, line="45", fit=True, ax=ax, markerfacecolor=INSPER_RED, markeredgecolor=INSPER_RED, alpha=0.7)
    ax.set_title("Q-Q plot dos resíduos vs. normal", fontweight="bold", pad=14)
    ax.set_xlabel("Quantis teóricos (normal padrão)", labelpad=10)
    ax.set_ylabel("Quantis empíricos (resíduos)", labelpad=10)
    salvar_figura(fig, nome_arquivo)


def chart_previsao(
    obs: pd.Series,
    media: pd.Series,
    ic80: pd.DataFrame,
    ic95: pd.DataFrame,
    titulo: str,
    nome_arquivo: str,
    janela: int = 60,
) -> None:
    fig, ax = plt.subplots(figsize=(13, 5.5))
    obs.iloc[-janela:].plot(ax=ax, color=INSPER_PRETO, lw=1.2, label="Observado")
    media.plot(ax=ax, color=INSPER_RED, lw=2.2, label="Previsão (média)")
    ax.fill_between(ic95.index, ic95.iloc[:, 0], ic95.iloc[:, 1], color=INSPER_RED, alpha=0.10, label="IC 95%")
    ax.fill_between(ic80.index, ic80.iloc[:, 0], ic80.iloc[:, 1], color=INSPER_RED, alpha=0.22, label="IC 80%")
    ax.set_title(titulo, fontweight="bold", pad=14)
    ax.set_xlabel("Tempo", labelpad=10)
    ax.set_ylabel("Índice de volume PMC", labelpad=10)
    ax.legend(frameon=False, loc="best")
    salvar_figura(fig, nome_arquivo, autofmt_xdate=True)


def rodar_autoarima(serie: pd.Series, season_length: int = 12) -> dict:
    """Roda statsforecast.AutoARIMA(season_length=12) e devolve a ordem + AICc."""
    if find_spec("statsforecast") is None:
        raise RuntimeError("statsforecast não instalado")
    from statsforecast import StatsForecast
    from statsforecast.models import AutoARIMA

    df = (
        serie.rename("y")
        .reset_index()
        .rename(columns={serie.index.name or "index": "ds"})
    )
    df["unique_id"] = "serie"
    df = df[["unique_id", "ds", "y"]]

    sf = StatsForecast(models=[AutoARIMA(season_length=season_length)], freq="MS")
    sf.fit(df=df)
    fitted = sf.fitted_[0, 0].model_

    # arma é (p, q, P, Q, s, d, D)
    p, q, P, Q, s, d, D = fitted["arma"]
    return {
        "p": int(p),
        "d": int(d),
        "q": int(q),
        "P": int(P),
        "D": int(D),
        "Q": int(Q),
        "s": int(s),
        "aicc": float(fitted.get("aicc", np.nan)),
        "loglik": float(fitted.get("loglik", np.nan)),
    }


def diagnosticar_residuos(modelo, prefix: str) -> dict:
    resid = modelo.resid.iloc[modelo.loglikelihood_burn :]

    chart_residuos_tempo(resid, f"{prefix}_07a_residuos_tempo.png")
    chart_residuos_hist(resid, f"{prefix}_07b_residuos_hist.png")
    chart_residuos_qq(resid, f"{prefix}_07c_residuos_qq.png")
    chart_acf(resid, "Resíduos do modelo", f"{prefix}_07d_residuos_acf.png", lags=36)

    lb = acorr_ljungbox(resid, lags=[12, 24, 36], return_df=True)
    arch_stat, arch_p, _, _ = het_arch(resid, nlags=12)
    jb_stat, jb_p = stats.jarque_bera(resid)

    return {
        "ljung_box": {int(k): float(v) for k, v in lb["lb_pvalue"].to_dict().items()},
        "arch_lm": {"stat": float(arch_stat), "pvalue": float(arch_p)},
        "jarque_bera": {
            "stat": float(jb_stat),
            "pvalue": float(jb_p),
            "skew": float(stats.skew(resid)),
            "kurtosis_excess": float(stats.kurtosis(resid)),
        },
    }


def main() -> None:
    setup_plotting()

    header(f"PMC SARIMA — UF: {UF_ESCOLHIDA}")
    serie = carregar_serie(UF_ESCOLHIDA)
    logger.info(f"N obs   : {len(serie)}")
    logger.info(f"Período : {serie.index.min().date()} -> {serie.index.max().date()}")
    logger.info(f"min/max : {serie.min():.2f} / {serie.max():.2f}")
    logger.info(f"média   : {serie.mean():.2f}  |  std: {serie.std():.2f}")

    prefix = "pmc_sp"
    resultados = {
        "uf": UF_ESCOLHIDA,
        "n_obs": int(len(serie)),
        "periodo": {
            "inicio": serie.index.min().strftime("%Y-%m"),
            "fim": serie.index.max().strftime("%Y-%m"),
        },
        "estatisticas": {
            "media": float(serie.mean()),
            "std": float(serie.std()),
            "min": float(serie.min()),
            "max": float(serie.max()),
        },
    }

    # 1) Análise descritiva
    header("PASSO 2: linha + ACF/PACF do nível")
    chart_serie(serie, f"PMC volume — {UF_ESCOLHIDA} (nível)", f"{prefix}_02a_serie.png")
    chart_acf(serie, f"{UF_ESCOLHIDA} nível", f"{prefix}_02b_acf.png", lags=48)
    chart_pacf(serie, f"{UF_ESCOLHIDA} nível", f"{prefix}_02c_pacf.png", lags=48)

    # STL
    header("PASSO 3: decomposição STL")
    stl = STL(serie, period=12, robust=True).fit()
    chart_componente_stl(serie, f"Observado — {UF_ESCOLHIDA}", INSPER_RED, f"{prefix}_03a_stl_obs.png")
    chart_componente_stl(stl.trend, "Tendência", INSPER_LARANJA, f"{prefix}_03b_stl_trend.png")
    chart_componente_stl(stl.seasonal, "Sazonalidade (período = 12)", INSPER_CREME, f"{prefix}_03c_stl_seas.png", centrar=True)
    chart_componente_stl(stl.resid, "Resíduo STL", INSPER_PRETO, f"{prefix}_03d_stl_resid.png", centrar=True)

    # Diferenciação
    header("PASSO 4: diferenciação")
    s_d1 = serie.diff().dropna()
    s_d12 = serie.diff(12).dropna()
    s_d1_12 = serie.diff().diff(12).dropna()
    chart_serie_diff(s_d1, r"$\Delta Y_t$", "1a diferença regular", f"{prefix}_04a_diff_reg.png")
    chart_serie_diff(s_d12, r"$\Delta_{12} Y_t$", "1a diferença sazonal", f"{prefix}_04b_diff_seas.png")
    chart_serie_diff(s_d1_12, r"$\Delta\,\Delta_{12} Y_t$", "regular + sazonal", f"{prefix}_04c_diff_reg_seas.png")

    # ADF/KPSS + ndiffs
    header("PASSO 5: ADF + KPSS + ndiffs")
    testes = {}
    for nome, s in [
        ("nivel", serie),
        ("d1", s_d1),
        ("d12", s_d12),
        ("d1_d12", s_d1_12),
    ]:
        adf_stat, adf_p = teste_adf(s)
        kp_stat, kp_p = teste_kpss(s)
        testes[nome] = {
            "adf_stat": adf_stat,
            "adf_pvalue": adf_p,
            "kpss_stat": kp_stat,
            "kpss_pvalue": kp_p,
        }
        logger.info(
            f"  {nome:8s}: ADF stat={adf_stat:+.3f} p={adf_p:.4f} | "
            f"KPSS stat={kp_stat:+.3f} p={kp_p:.4f}"
        )

    ndiffs_d = estimar_ndiffs(serie)
    nsdiffs_D = estimar_nsdiffs(serie, season=12)
    logger.info(f"  ndiffs estimado (KPSS-based): d = {ndiffs_d}, D = {nsdiffs_D}")
    resultados["testes_estac"] = testes
    resultados["ndiffs_estimado"] = {"d": ndiffs_d, "D": nsdiffs_D}

    # ACF/PACF da série diferenciada
    chart_acf(s_d1_12, r"$\Delta\,\Delta_{12}$ — diferenciada", f"{prefix}_06a_acf_diff.png", lags=48)
    chart_pacf(s_d1_12, r"$\Delta\,\Delta_{12}$ — diferenciada", f"{prefix}_06b_pacf_diff.png", lags=48)

    # AutoARIMA
    header("PASSO 6: AutoARIMA(season_length=12)")
    auto = rodar_autoarima(serie, season_length=12)
    logger.info(f"  ordem = ({auto['p']},{auto['d']},{auto['q']})({auto['P']},{auto['D']},{auto['Q']})_12")
    logger.info(f"  AICc  = {auto['aicc']:.2f}   loglik = {auto['loglik']:.2f}")
    resultados["auto_arima"] = auto

    # Reestima com SARIMAX usando a ordem do AutoARIMA pra ter
    # diagnostico/forecast com get_forecast(level)
    modelo = SARIMAX(
        serie,
        order=(auto["p"], auto["d"], auto["q"]),
        seasonal_order=(auto["P"], auto["D"], auto["Q"], 12),
        enforce_stationarity=False,
        enforce_invertibility=False,
    ).fit(disp=False)
    logger.info(modelo.summary())
    resultados["sarimax"] = {
        "aic": float(modelo.aic),
        "bic": float(modelo.bic),
        "loglik": float(modelo.llf),
    }

    # Diagnóstico
    header("PASSO 7: diagnóstico dos resíduos")
    diag = diagnosticar_residuos(modelo, prefix)
    resultados["diagnostico"] = diag
    logger.info(f"  Ljung-Box pvalues: {diag['ljung_box']}")
    logger.info(f"  ARCH-LM pvalue   : {diag['arch_lm']['pvalue']:.4f}")
    logger.info(f"  Jarque-Bera pval : {diag['jarque_bera']['pvalue']:.4f}")

    # Forecast 24m com IC 80% e 95%
    header("PASSO 8: forecast 24 meses (IC 80% e 95%)")
    fc = modelo.get_forecast(steps=24)
    media = fc.predicted_mean
    ic80 = fc.conf_int(alpha=0.20)  # IC 80% = alpha 0.20
    ic95 = fc.conf_int(alpha=0.05)  # IC 95% = alpha 0.05

    chart_previsao(
        serie,
        media,
        ic80,
        ic95,
        f"{UF_ESCOLHIDA} — Forecast SARIMA 24m (IC 80% / 95%)",
        f"{prefix}_08_forecast_24m.png",
        janela=60,
    )

    tab = pd.DataFrame(
        {
            "previsao": media.round(2),
            "ic80_inf": ic80.iloc[:, 0].round(2),
            "ic80_sup": ic80.iloc[:, 1].round(2),
            "ic95_inf": ic95.iloc[:, 0].round(2),
            "ic95_sup": ic95.iloc[:, 1].round(2),
            "amplitude_ic95": (ic95.iloc[:, 1] - ic95.iloc[:, 0]).round(2),
        }
    )
    tab.index = tab.index.strftime("%Y-%m")
    logger.info(tab.to_string())
    resultados["forecast"] = {
        "h1": {
            "data": tab.index[0],
            "media": float(media.iloc[0]),
            "ic80": [float(ic80.iloc[0, 0]), float(ic80.iloc[0, 1])],
            "ic95": [float(ic95.iloc[0, 0]), float(ic95.iloc[0, 1])],
        },
        "h24": {
            "data": tab.index[-1],
            "media": float(media.iloc[-1]),
            "ic80": [float(ic80.iloc[-1, 0]), float(ic80.iloc[-1, 1])],
            "ic95": [float(ic95.iloc[-1, 0]), float(ic95.iloc[-1, 1])],
        },
        "ultimo_observado": {
            "data": serie.index[-1].strftime("%Y-%m"),
            "valor": float(serie.iloc[-1]),
        },
        "amplitude_ic95_h1": float(ic95.iloc[0, 1] - ic95.iloc[0, 0]),
        "amplitude_ic95_h24": float(ic95.iloc[-1, 1] - ic95.iloc[-1, 0]),
    }

    # UFs de contraste para responder pergunta 5
    header("Comparativo: AutoARIMA em UFs de contraste")
    contraste = {}
    for outra in UFS_CONTRASTE:
        s_outra = carregar_serie(outra)
        a = rodar_autoarima(s_outra, season_length=12)
        a["uf"] = outra
        a["n_obs"] = int(len(s_outra))
        contraste[outra] = a
        logger.info(
            f"  {outra:20s}: ({a['p']},{a['d']},{a['q']})({a['P']},{a['D']},{a['Q']})_12 "
            f"AICc={a['aicc']:.2f}"
        )
    resultados["contraste"] = contraste

    # Persiste
    RELATORIO_JSON.write_text(json.dumps(resultados, ensure_ascii=False, indent=2))
    logger.info(f"\nDados gravados em {RELATORIO_JSON}")

    header("PIPELINE COMPLETO")
    logger.info(f"  Figuras : {FIGS_DIR}")


if __name__ == "__main__":
    main()
