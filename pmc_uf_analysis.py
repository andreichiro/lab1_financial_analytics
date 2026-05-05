"""
Lab 1 - Financial Analytics

Aluno: André Katsurada

Tarefas
--------------------
    1. Carrega a série de volume PMC para a UF escolhida.
    2. Análise descritiva: linha + ACF + PACF do nível.
    3. Decompõe (STL) em tendência + sazonalidade + resíduo.
    4. Aplica diferenças (regular e/ou sazonal).
    5. Verifica com ADF + KPSS e estima ndiffs (regular e sazonal).
    6. Ajusta SARIMA via AutoARIMA(season_length=12).
    7. Diagnóstico dos resíduos (Ljung-Box, ARCH-LM, Jarque-Bera, ACF, Q-Q).
    8. Forecast 24 meses com IC 80% e 95%.

UF escolhida: São Paulo

Dados:
https://github.com/padsInsper/202632-fa/releases/download/data/pmc_volume_uf.csv
"""

from __future__ import annotations

import json
import logging
import unicodedata
import warnings
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

# Backend "Agg" = non-interactive. Não abre janela, só renderiza em arquivo.
# Tem que ser SETADO antes de importar pyplot, senão não pega.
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
from statsmodels.tsa.statespace.sarimax import SARIMAX, SARIMAXResults
from statsmodels.tsa.stattools import adfuller, kpss

if TYPE_CHECKING:
    from collections.abc import Iterator

    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

# warnings
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=InterpolationWarning)
warnings.filterwarnings("ignore", category=ValueWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning, module="statsmodels")


# logging
logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


# Cores Insper 
class InsperColors:
    """Paleta institucional. Use InsperColors.RED em vez de string solta."""

    RED = "#E50505"
    LARANJA = "#F89D49"
    CREME = "#FFCFA2"
    PRETO = "#000000"


# Constantes 
SEASON_PERIOD = 12              # sazonalidade mensal -> ciclo anual
FORECAST_HORIZON_MONTHS = 24    # 2 anos à frente
ACF_LAGS_NIVEL = 48             # 4 anos de lags pra enxergar picos sazonais
ACF_LAGS_RESID = 36             # 3 anos p/ diagnóstico
ALPHA_IC80 = 0.20               # IC 80%  = alpha 0.20
ALPHA_IC95 = 0.05               # IC 95%  = alpha 0.05
JANELA_FORECAST_PLOT = 60       # qtos meses do passado mostrar no chart de forecast
NDIFFS_MAX = 2                  # cap nas diferenças regulares
NSDIFFS_MAX = 1                 # cap nas diferenças sazonais
KPSS_ALPHA = 0.05               # nível de significância dos testes
LJUNG_BOX_LAGS = [12, 24, 36]   # 1, 2 e 3 anos
ARCH_LM_LAGS = 12               # 1 ano


# Paths
HERE = Path(__file__).resolve().parent
DATA_FILE = HERE / "pmc_volume_uf.csv"
FIGS_DIR = HERE / "figs"
FIGS_DIR.mkdir(exist_ok=True)
RELATORIO_JSON = HERE / "relatorio_dados.json"


# UFs
UF_ESCOLHIDA = "São Paulo"
UFS_CONTRASTE = ["Roraima", "Distrito Federal"]


# Schemas (normalmente seriam dataclassess)
class AutoArimaResult(TypedDict):
    p: int
    d: int
    q: int
    P: int
    D: int
    Q: int
    s: int
    aicc: float
    loglik: float

class ArchLmResult(TypedDict):
    stat: float
    pvalue: float

class JarqueBeraResult(TypedDict):
    stat: float
    pvalue: float
    skew: float
    kurtosis_excess: float

class DiagnosticoResult(TypedDict):
    ljung_box: dict[int, float]
    arch_lm: ArchLmResult
    jarque_bera: JarqueBeraResult


# Helpers de IO/logging/plotting
def _uf_slug(uf: str) -> str:
    """'São Paulo' -> 'sao_paulo'. Tira acentos via NFKD e troca espaços."""
    nfkd = unicodedata.normalize("NFKD", uf)
    sem_acentos = "".join(c for c in nfkd if not unicodedata.combining(c))
    return sem_acentos.lower().replace(" ", "_")

def setup_plotting() -> None:
    """Configura o tema dos charts via seaborn; se seaborn não estiver instalado, usa só rcParams do matplotlib."""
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
        # seaborn ausente → só rcParams essenciais
        plt.rcParams.update(
            {
                "figure.figsize": (12, 4.5),
                "axes.spines.top": False,
                "axes.spines.right": False,
                "font.size": 11,
            }
        )


def header(titulo: str, char: str = "=", width: int = 72) -> None:
    """Helper que imprime um header de seção c/ barra horizontal em volta."""
    logger.info("")
    logger.info(char * width)
    logger.info(titulo)
    logger.info(char * width)


def salvar_figura(
    fig: Figure, nome_arquivo: str, autofmt_xdate: bool = False
) -> None:
    """Salva a figura em FIGS_DIR e fecha pra liberar memória."""
    if autofmt_xdate:
        fig.autofmt_xdate()
    caminho = FIGS_DIR / nome_arquivo
    fig.savefig(caminho, dpi=130, bbox_inches="tight", pad_inches=0.4, facecolor="white")
    plt.close(fig)
    logger.info("        => salvo em figs/%s", nome_arquivo)


@contextmanager
def chart_padrao(
    titulo: str,
    xlabel: str,
    ylabel: str,
    nome_arquivo: str,
    figsize: tuple[float, float] = (13, 5.5),
    autofmt_xdate: bool = False,
) -> Iterator[Axes]:
    """Context manager que cria fig+ax, deixa o caller plotar dentro do with,
    e ao fim aplica título/labels padronizados e salva.
    """
    fig, ax = plt.subplots(figsize=figsize)
    yield ax
    ax.set_title(titulo, fontweight="bold", pad=14)
    ax.set_xlabel(xlabel, labelpad=10)
    ax.set_ylabel(ylabel, labelpad=10)
    salvar_figura(fig, nome_arquivo, autofmt_xdate=autofmt_xdate)


# Load
def carregar_serie(uf: str) -> pd.Series:
    """Lê o CSV PMC e devolve a série mensal de volume_idx pra UF.

    Filtra por UF, força frequência mensal "MS" e preenche eventuais
    buracos por interpolação linear (avisa via warning se houver).
    """
    df = pd.read_csv(DATA_FILE, parse_dates=["data"])
    sub = df[df["uf"] == uf].sort_values("data")
    if sub.empty:
        raise ValueError(f"UF não encontrada: {uf}")

    # constrói a Series com índice de datas + frequência mensal
    s = pd.Series(
        sub["volume_idx"].astype(float).to_numpy(),
        index=pd.DatetimeIndex(sub["data"]),
    )
    s = s.asfreq("MS")

    # interpolação linear de buracos; se houver, avisa
    n_buracos = int(s.isna().sum())
    if n_buracos > 0:
        warnings.warn(
            f"[carregar_serie] {n_buracos} faltante(s) em '{uf}' preenchido(s) por interpolação linear",
            UserWarning,
            stacklevel=2,
        )
        s = s.interpolate()
    s.name = f"pmc_{_uf_slug(uf)}"
    return s


# Charts
def chart_serie(serie: pd.Series, titulo: str, nome_arquivo: str) -> None:
    """Plota a série em nível como linha temporal."""
    with chart_padrao(
        titulo=titulo,
        xlabel="Tempo",
        ylabel="Índice de volume PMC (base = 2022 = 100)",
        nome_arquivo=nome_arquivo,
        autofmt_xdate=True,
    ) as ax:
        ax.plot(serie, color=InsperColors.RED, lw=1.2)
        ax.axhline(
            serie.mean(),
            color=InsperColors.PRETO,
            ls="--",
            alpha=0.6,
            label=f"média = {serie.mean():.2f}",
        )
        ax.legend(loc="best", frameon=False)


def chart_acf(
    serie: pd.Series, titulo: str, nome_arquivo: str, lags: int = ACF_LAGS_NIVEL
) -> None:
    """Plota a ACF da série."""
    with chart_padrao(
        titulo=f"ACF — {titulo}",
        xlabel="Lag (meses)",
        ylabel="Autocorrelação",
        nome_arquivo=nome_arquivo,
    ) as ax:
        plot_acf(
            serie.dropna(),  # ACF aparentemente n pode receber NaN
            lags=lags,
            zero=False,  # esconde lag 0
            ax=ax,
            color=InsperColors.PRETO,
            vlines_kwargs={"colors": InsperColors.PRETO},
        )


def chart_pacf(
    serie: pd.Series, titulo: str, nome_arquivo: str, lags: int = ACF_LAGS_NIVEL
) -> None:
    """Plota a PACF da série."""
    with chart_padrao(
        titulo=f"PACF — {titulo}",
        xlabel="Lag (meses)",
        ylabel="Autocorrelação parcial",
        nome_arquivo=nome_arquivo,
    ) as ax:
        plot_pacf(
            serie.dropna(),
            lags=lags,
            zero=False,
            method="ywm",  # Yule-Walker modified — evita warning em séries pequenas
            ax=ax,
            color=InsperColors.PRETO,
            vlines_kwargs={"colors": InsperColors.PRETO},
        )


def chart_serie_diff(
    serie_d: pd.Series, label: str, descricao: str, nome_arquivo: str
) -> None:
    """Plota série diferenciada.

    A idéia é q série estacionária deve oscilar em torno de zero, s/ deriva
    e c/ amplitude relativamente constante.
    """
    with chart_padrao(
        titulo=f"{label}   —   {descricao}",
        xlabel="Tempo",
        ylabel="Variação",
        nome_arquivo=nome_arquivo,
        figsize=(13, 5.0),
        autofmt_xdate=True,
    ) as ax:
        ax.plot(serie_d, color=InsperColors.LARANJA, lw=1.1)
        ax.axhline(0, color="gray", ls="--", alpha=0.5)


def chart_componente_stl(
    componente: pd.Series,
    nome: str,
    cor: str,
    nome_arquivo: str,
    centrar: bool = False,
) -> None:
    """Plota um componente da decomposição STL."""
    with chart_padrao(
        titulo=nome,
        xlabel="Tempo",
        ylabel=nome,
        nome_arquivo=nome_arquivo,
        figsize=(13, 4.5),
        autofmt_xdate=True,
    ) as ax:
        ax.plot(componente, color=cor, lw=1.1)
        if centrar:
            ax.axhline(0, color="gray", ls="--", alpha=0.5)


def chart_residuos_tempo(resid: pd.Series, nome_arquivo: str) -> None:
    """Resíduos plotados em sequência temporal."""
    with chart_padrao(
        titulo="Resíduos no tempo",
        xlabel="Tempo",
        ylabel="Resíduo",
        nome_arquivo=nome_arquivo,
        figsize=(13, 5.0),
        autofmt_xdate=True,
    ) as ax:
        ax.plot(resid, color=InsperColors.RED, lw=0.9)
        ax.axhline(0, color="gray", ls="--", alpha=0.5)


def chart_residuos_hist(resid: pd.Series, nome_arquivo: str) -> None:
    """Histograma dos resíduos com a curva da normal sobreposta."""
    with chart_padrao(
        titulo="Histograma dos resíduos vs. normal",
        xlabel="Valor do resíduo",
        ylabel="Densidade",
        nome_arquivo=nome_arquivo,
        figsize=(9, 5.5),
    ) as ax:
        # density=True normaliza pra área 1 -> dá pra comparar diretamente
        # com a densidade da normal teórica
        ax.hist(
            resid,
            bins=30,
            density=True,
            color=InsperColors.LARANJA,
            edgecolor=InsperColors.PRETO,
            alpha=0.7,
            label="Resíduos",
        )
        # curva normal usando média e desvio dos resíduos
        x = np.linspace(resid.min(), resid.max(), 200)
        ax.plot(
            x,
            stats.norm.pdf(x, resid.mean(), resid.std()),
            color=InsperColors.RED,
            lw=2,
            label="Normal teórica",
        )
        ax.legend(frameon=False)


def chart_residuos_qq(resid: pd.Series, nome_arquivo: str) -> None:
    """Q-Q plot: quantis empíricos vs. quantis teóricos da normal."""
    with chart_padrao(
        titulo="Q-Q plot dos resíduos vs. normal",
        xlabel="Quantis teóricos (normal padrão)",
        ylabel="Quantis empíricos (resíduos)",
        nome_arquivo=nome_arquivo,
        figsize=(7, 7),
    ) as ax:
        # line='45' desenha a diagonal y=x; fit=True padroniza pelos quantis
        # da normal estimada com média e variância dos resíduos.
        qqplot(
            resid,
            line="45",
            fit=True,
            ax=ax,
            markerfacecolor=InsperColors.RED,
            markeredgecolor=InsperColors.RED,
            alpha=0.7,
        )


def chart_previsao(
    obs: pd.Series,
    media: pd.Series,
    ic80: pd.DataFrame,
    ic95: pd.DataFrame,
    titulo: str,
    nome_arquivo: str,
    janela: int = JANELA_FORECAST_PLOT,
) -> None:
    """Plota observado recente + previsão pontual + duas faixas de IC.

    Janela = quantos meses do passado mostrar pra dar contexto. As duas
    faixas (95% mais clara, 80% mais escura) ficam encavaladas — o IC 95%
    sempre contém o IC 80% por construção.
    """
    with chart_padrao(
        titulo=titulo,
        xlabel="Tempo",
        ylabel="Índice de volume PMC",
        nome_arquivo=nome_arquivo,
        autofmt_xdate=True,
    ) as ax:
        obs.iloc[-janela:].plot(ax=ax, color=InsperColors.PRETO, lw=1.2, label="Observado")
        media.plot(ax=ax, color=InsperColors.RED, lw=2.2, label="Previsão (média)")
        # fill_between pinta faixa entre limites inferior (col 0) e superior (col 1)
        ax.fill_between(
            ic95.index, ic95.iloc[:, 0], ic95.iloc[:, 1],
            color=InsperColors.RED, alpha=0.10, label="IC 95%",
        )
        ax.fill_between(
            ic80.index, ic80.iloc[:, 0], ic80.iloc[:, 1],
            color=InsperColors.RED, alpha=0.22, label="IC 80%",
        )
        ax.legend(frameon=False, loc="best")


# ---------------------------------------------------------------------------
# Testes de estacionariedade
# ---------------------------------------------------------------------------
def teste_adf(serie: pd.Series) -> tuple[float, float]:
    """Roda ADF c/ autolag=AIC e devolve (stat, p-valor).

    adfuller (ADF) — H0 = tem raiz unitária (não-estacionária);
    rejeitar H0 (p < 0.05) = estacionária.
        docs: https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.adfuller.html
        idea: https://otexts.com/fpp3/stationarity.html#unit-root-tests

    Intuição: estima Y_t = alpha + beta * Y_{t-1} + ... + epsilon_t e
    testa se beta = 1 (random walk, raiz unitária = não-estacionária)
    ou beta < 1 (puxa pra média = estacionária).
    """
    res = adfuller(serie.dropna(), autolag="AIC")
    return float(res[0]), float(res[1])


def teste_kpss(serie: pd.Series) -> tuple[float, float]:
    """Roda KPSS c/ regression='c' e devolve (stat, p-valor).

    kpss — H0 = é estacionária; NÃO rejeitar (p >= 0.05) = estacionária.
    Usar ADF e KPSS juntos serve como dupla confirmação (hipóteses invertidas).
        docs: https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.kpss.html

    KPSS testa estacionariedade em torno de uma constante (média != 0).
    Pra testar em torno de tendência linear, usaria regression='ct'.
    """
    res = kpss(serie.dropna(), regression="c", nlags="auto")
    return float(res[0]), float(res[1])


def estimar_ndiffs(
    serie: pd.Series, max_d: int = NDIFFS_MAX, alpha: float = KPSS_ALPHA
) -> int:
    """Estima n de diferenças regulares (KPSS-based, à la pmdarima.ndiffs).

    Aplica diferenças sucessivas; para na 1a vez que KPSS NÃO rejeita H0
    (i.e. série já tá estacionária). Devolve 0 se o nível já é estacionário.
    Cap em max_d pra evitar diferenciar pra sempre se a série for ruim.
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


def estimar_nsdiffs(
    serie: pd.Series,
    season: int = SEASON_PERIOD,
    max_D: int = NSDIFFS_MAX,
    alpha: float = KPSS_ALPHA,
) -> int:
    """Estima n de diferenças sazonais.

    Heurística simples: testa estacionariedade via KPSS; se rejeita, aplica
    Y_t - Y_{t-s} (diferença sazonal) e repete. O AutoARIMA usa um teste
    + sofisticado (Canova-Hansen via OCSB), mas pra fins didáticos esse
    KPSS empilhado dá uma boa aproximação. Cap em max_D=1 (raro precisar
    de duas diferenças sazonais em séries econômicas).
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


# autoarima + sarimax
def rodar_autoarima(
    serie: pd.Series, season_length: int = SEASON_PERIOD
) -> AutoArimaResult:
    """Roda statsforecast.AutoARIMA e devolve a ordem + AICc + loglik.

    AutoARIMA é uma busca automática da melhor ordem (p,d,q,P,D,Q) por AICc.
        docs StatsForecast: https://nixtlaverse.nixtla.io/statsforecast/src/core/core.html
        docs AutoARIMA:     https://nixtlaverse.nixtla.io/statsforecast/src/core/models.html#autoarima

    Como o algoritmo funciona:
        1. Decide d e D via testes de raiz unitária (KPSS / OCSB).
        2. Faz busca em grade restrita sobre p, q, P, Q (algoritmo HK).
        3. Escolhe a combinação com menor AICc (AIC corrigido pra
           amostras pequenas).
    """
    # Import lazy
    try:
        from statsforecast import StatsForecast
        from statsforecast.models import AutoARIMA
    except ImportError as e:
        raise RuntimeError("statsforecast não instalado: rode `uv sync`") from e

    # statsforecast espera DataFrame com colunas:
    #   unique_id (id da série), ds (date stamp), y (valor).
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

    # arma é a tupla (p, q, P, Q, s, d, D) — note a ordem inusual: q vem
    # antes de d, e d/D ficam no final.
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


def ajustar_sarimax(serie: pd.Series, ordem: AutoArimaResult) -> SARIMAXResults:
    """Reestima SARIMA usando a ordem que o AutoARIMA escolheu.

    SARIMAX (statsmodels) é a versão "completa" de SARIMA. O "X" no final
    indica que ela aceita variáveis exógenas. 
        docs: https://www.statsmodels.org/stable/generated/statsmodels.tsa.statespace.sarimax.SARIMAX.html
        teoria: https://otexts.com/fpp3/seasonal-arima.html

    enforce_*=False ajuda a convergência do MLE em parâmetros próximos
    da fronteira de invertibilidade/estacionariedade.
    """
    return SARIMAX(
        serie,
        order=(ordem["p"], ordem["d"], ordem["q"]),
        seasonal_order=(ordem["P"], ordem["D"], ordem["Q"], SEASON_PERIOD),
        enforce_stationarity=False,
        enforce_invertibility=False,
    ).fit(disp=False)  # disp=False esconde output do otimizador


# ---------------------------------------------------------------------------
# Diagnóstico dos resíduos
# ---------------------------------------------------------------------------
def diagnosticar_residuos(modelo: SARIMAXResults, prefix: str) -> DiagnosticoResult:
    """Avalia se os resíduos do modelo são "ruído branco".

    Idéia: se um SARIMA capturou a estrutura dinâmica dos dados, os resíduos
    e_t = Y_t - Y_t_chapeu devem ser:
        - sem autocorrelação (Ljung-Box n rejeita)
        - com variância constante (ARCH-LM n rejeita)
        - aproximadamente normais (Jarque-Bera n rejeita; aparentemente
          outliers afetam bastante)

    Se algum desses falhar, o modelo n tá mto bom.

    Salva 4 charts (resid no tempo, histograma, Q-Q, ACF dos resíduos) e
    devolve um dict c/ p-valores dos 3 testes formais.
    """
    # Pega os resíduos descartando os primeiros loglikelihood_burn valores.
    # Os 1o's resíduos do filtro de Kalman aparentemente n são confiáveis
    # mas o próprio modelo já informa qtos descartar.
    resid = modelo.resid.iloc[modelo.loglikelihood_burn :]

    chart_residuos_tempo(resid, f"{prefix}_07a_residuos_tempo.png")
    chart_residuos_hist(resid, f"{prefix}_07b_residuos_hist.png")
    chart_residuos_qq(resid, f"{prefix}_07c_residuos_qq.png")
    chart_acf(resid, "Resíduos do modelo", f"{prefix}_07d_residuos_acf.png", lags=ACF_LAGS_RESID)

    # acorr_ljungbox -> "ainda sobrou autocorrelação nos resíduos?"
    # Em vez de testar se a ACF do resíduo no lag k é zero individualmente,
    # testa junto se as primeiras k autocorrelações são todas zero.
    # H0: resíduos = ruído branco. Testamos em 1, 2 e 3 anos (12, 24, 36).
    #   docs: https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.acorr_ljungbox.html
    lb = acorr_ljungbox(resid, lags=LJUNG_BOX_LAGS, return_df=True)

    # het_arch -> "a variância do resíduo varia no tempo? (clusters de
    # volatilidade)". Regride e_t^2 contra e_{t-1}^2, ..., e_{t-12}^2. Se os
    # quadrados dos resíduos são autocorrelacionados, há cluster de
    # volatilidade (períodos agitados seguem agitados). H0: sem ARCH.
    # Se rejeitar, o sarima tá ok mas vc precisa de um GARCH na variância
    # pra uma previsão melhor.
    #   docs: https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.het_arch.html
    arch_stat, arch_p, _, _ = het_arch(resid, nlags=ARCH_LM_LAGS)

    # Jarque-Bera: combina assimetria + curtose dos resíduos numa só
    # estatística (segue chi-quadrado_2 sob H0). H0: resíduos são normais.
    # Outliers afetam, nesse caso IC da previsão pode ser otimista demais.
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


# Funções p/ pipeline
def analise_descritiva(serie: pd.Series, prefix: str, uf: str) -> None:
    """Linha + ACF + PACF do nível."""
    chart_serie(serie, f"PMC volume — {uf} (nível)", f"{prefix}_02a_serie.png")
    chart_acf(serie, f"{uf} nível", f"{prefix}_02b_acf.png", lags=ACF_LAGS_NIVEL)
    chart_pacf(serie, f"{uf} nível", f"{prefix}_02c_pacf.png", lags=ACF_LAGS_NIVEL)


def decomposicao_stl(serie: pd.Series, prefix: str, uf: str) -> None:
    """Decompõe (STL) em tendência + sazonalidade + resíduo, plota cada um.

    STL = Seasonal-Trend decomposition using Loess. Algoritmo que separa
    uma série em 3 componentes (tendência + sazonalidade + resíduo). Bom
    pra justificar antes de modelar se vale a pena diferenciar (d>=1)
    e/ou sazonalmente diferenciar (D>=1).
        docs: https://www.statsmodels.org/stable/generated/statsmodels.tsa.seasonal.STL.html
        ideia: https://otexts.com/fpp3/stl.html
    """
    stl = STL(serie, period=SEASON_PERIOD, robust=True).fit()
    chart_componente_stl(serie, f"Observado — {uf}", InsperColors.RED, f"{prefix}_03a_stl_obs.png")
    chart_componente_stl(stl.trend, "Tendência", InsperColors.LARANJA, f"{prefix}_03b_stl_trend.png")
    chart_componente_stl(
        stl.seasonal, f"Sazonalidade (período = {SEASON_PERIOD})",
        InsperColors.CREME, f"{prefix}_03c_stl_seas.png", centrar=True,
    )
    chart_componente_stl(stl.resid, "Resíduo STL", InsperColors.PRETO, f"{prefix}_03d_stl_resid.png", centrar=True)


def aplicar_diferencas(
    serie: pd.Series, prefix: str
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Aplica primeira diferença regular, primeira diferença sazonal (lag 12 meses),
    e a combinação: diferença regular seguida de diferença sazonal no mesmo período.

    A diferença regular tira grande parte da tendência; a diferenciação sazonal
    empurra para fora os padrões que se repetem a cada doze meses. Juntando as duas,
    a série deve oscilar perto de zero com amplitude relativamente estável (mais próxima
    de uma série estacionária antes de modelar SARIMA).
    """
    s_d1 = serie.diff().dropna()
    s_d12 = serie.diff(SEASON_PERIOD).dropna()
    s_d1_12 = serie.diff().diff(SEASON_PERIOD).dropna()
    chart_serie_diff(s_d1, r"$\Delta Y_t$", "1a diferença regular", f"{prefix}_04a_diff_reg.png")
    chart_serie_diff(s_d12, r"$\Delta_{12} Y_t$", "1a diferença sazonal", f"{prefix}_04b_diff_seas.png")
    chart_serie_diff(s_d1_12, r"$\Delta\,\Delta_{12} Y_t$", "regular + sazonal", f"{prefix}_04c_diff_reg_seas.png")
    return s_d1, s_d12, s_d1_12


def testes_estacionariedade(
    serie: pd.Series,
    s_d1: pd.Series,
    s_d12: pd.Series,
    s_d1_12: pd.Series,
) -> dict[str, dict[str, float]]:
    """ADF + KPSS em todas as versões da série. Loga e retorna o dict.

    Esperado pra essa série:
        Nível       : ADF NÃO rejeita | KPSS rejeita     -> não-estac.
        Y_t         : ADF rejeita     | KPSS NÃO rejeita -> estacionária
    """
    testes: dict[str, dict[str, float]] = {}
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
            "  %-8s: ADF stat=%+.3f p=%.4f | KPSS stat=%+.3f p=%.4f",
            nome, adf_stat, adf_p, kp_stat, kp_p,
        )
    return testes


def gerar_forecast(
    modelo: SARIMAXResults,
    horizonte: int = FORECAST_HORIZON_MONTHS,
) -> tuple[pd.Series, pd.DataFrame, pd.DataFrame]:
    """Devolve (média, IC 80%, IC 95%) p/ os `horizonte` próximos meses."""
    fc = modelo.get_forecast(steps=horizonte)
    media = fc.predicted_mean
    ic80 = fc.conf_int(alpha=ALPHA_IC80)
    ic95 = fc.conf_int(alpha=ALPHA_IC95)
    return media, ic80, ic95


def rodar_contraste(ufs: list[str]) -> dict[str, dict]:
    """AutoARIMA em UFs de perfil bem diferente do escolhido (pergunta 5)."""
    contraste: dict[str, dict] = {}
    for outra in ufs:
        s_outra = carregar_serie(outra)
        a: dict = dict(rodar_autoarima(s_outra, season_length=SEASON_PERIOD))
        a["uf"] = outra
        a["n_obs"] = int(len(s_outra))
        contraste[outra] = a
        logger.info(
            "  %-20s: (%d,%d,%d)(%d,%d,%d)_12 AICc=%.2f",
            outra, a["p"], a["d"], a["q"], a["P"], a["D"], a["Q"], a["aicc"],
        )
    return contraste


# Main: orquestração + resultados
def main() -> None:
    """Pipeline completo: load -> descritiva -> testes -> AutoARIMA ->
    diagnóstico -> forecast 24m. Persiste tudo em relatorio_dados.json."""
    setup_plotting()

    header(f"PMC SARIMA — UF: {UF_ESCOLHIDA}")
    serie = carregar_serie(UF_ESCOLHIDA)
    logger.info("N obs   : %d", len(serie))
    logger.info("Período : %s -> %s", serie.index.min().date(), serie.index.max().date())
    logger.info("min/max : %.2f / %.2f", serie.min(), serie.max())
    logger.info("média   : %.2f  |  std: %.2f", serie.mean(), serie.std())

    # prefix derivado da UF: garante que figs/index.qmd/report_from_json.py
    # fiquem coerentes mesmo trocando UF_ESCOLHIDA.
    prefix = f"pmc_{_uf_slug(UF_ESCOLHIDA)}"
    resultados: dict = {
        "uf": UF_ESCOLHIDA,
        "prefix": prefix,  # consumido por report_from_json.py / Quarto index.qmd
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
    analise_descritiva(serie, prefix, UF_ESCOLHIDA)

    # 2) Decomposição STL
    header("PASSO 3: decomposição STL")
    decomposicao_stl(serie, prefix, UF_ESCOLHIDA)

    # 3) Diferenciação
    header("PASSO 4: diferenciação")
    s_d1, s_d12, s_d1_12 = aplicar_diferencas(serie, prefix)

    # 4) Testes formais ADF + KPSS + ndiffs
    header("PASSO 5: ADF + KPSS + ndiffs")
    testes = testes_estacionariedade(serie, s_d1, s_d12, s_d1_12)

    # ndiffs / nsdiffs: estilo pmdarima.ndiffs / nsdiffs. Deve bater
    # com o que o AutoARIMA escolher adiante 
    ndiffs_d = estimar_ndiffs(serie)
    nsdiffs_D = estimar_nsdiffs(serie, season=SEASON_PERIOD)
    logger.info("  ndiffs estimado (KPSS-based): d = %d, D = %d", ndiffs_d, nsdiffs_D)
    resultados["testes_estac"] = testes
    resultados["ndiffs_estimado"] = {"d": ndiffs_d, "D": nsdiffs_D}

    # ACF/PACF da série já estacionária (ΔΔ_12), só pra ver visualmente
    # quais (p,q,P,Q) o AutoARIMA "deveria" escolher.
    chart_acf(s_d1_12, r"$\Delta\,\Delta_{12}$ — diferenciada", f"{prefix}_06a_acf_diff.png", lags=ACF_LAGS_NIVEL)
    chart_pacf(s_d1_12, r"$\Delta\,\Delta_{12}$ — diferenciada", f"{prefix}_06b_pacf_diff.png", lags=ACF_LAGS_NIVEL)

    # 5) AutoARIMA + reestima com SARIMAX
    header(f"PASSO 6: AutoARIMA(season_length={SEASON_PERIOD})")
    auto = rodar_autoarima(serie, season_length=SEASON_PERIOD)
    logger.info(
        "  ordem = (%d,%d,%d)(%d,%d,%d)_12  AICc = %.2f  loglik = %.2f",
        auto["p"], auto["d"], auto["q"], auto["P"], auto["D"], auto["Q"],
        auto["aicc"], auto["loglik"],
    )
    resultados["auto_arima"] = dict(auto)

    modelo = ajustar_sarimax(serie, auto)
    logger.info(modelo.summary())
    resultados["sarimax"] = {
        "aic": float(modelo.aic),
        "bic": float(modelo.bic),
        "loglik": float(modelo.llf),
    }

    # 6) Diagnóstico
    header("PASSO 7: diagnóstico dos resíduos")
    diag = diagnosticar_residuos(modelo, prefix)
    resultados["diagnostico"] = dict(diag)
    logger.info("  Ljung-Box pvalues: %s", diag["ljung_box"])
    logger.info("  ARCH-LM pvalue   : %.4f", diag["arch_lm"]["pvalue"])
    logger.info("  Jarque-Bera pval : %.4f", diag["jarque_bera"]["pvalue"])

    # 7) Forecast 24m
    header(f"PASSO 8: forecast {FORECAST_HORIZON_MONTHS} meses (IC 80% e 95%)")
    media, ic80, ic95 = gerar_forecast(modelo, horizonte=FORECAST_HORIZON_MONTHS)

    chart_previsao(
        serie, media, ic80, ic95,
        f"{UF_ESCOLHIDA} — Forecast SARIMA {FORECAST_HORIZON_MONTHS}m (IC 80% / 95%)",
        f"{prefix}_08_forecast_24m.png",
        janela=JANELA_FORECAST_PLOT,
    )

    # Tabela mês a mês c/ ambos os ICs.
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

    # 8) Comparativo (UFs de contraste)
    header("Comparativo: AutoARIMA em UFs de contraste")
    resultados["contraste"] = rodar_contraste(UFS_CONTRASTE)

    # Persiste tudo em JSON consumido pelo relatório Quarto (index.qmd → report_from_json)
    with RELATORIO_JSON.open("w", encoding="utf-8") as f:
        json.dump(resultados, f, ensure_ascii=False, indent=2)
    logger.info("\nDados gravados em %s", RELATORIO_JSON)

    header("PIPELINE COMPLETO")
    logger.info("  Figuras : %s", FIGS_DIR)


if __name__ == "__main__":
    main()
