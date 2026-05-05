"""
Lab 1 - Financial Analytics

Aluno: André Katsurada
"""

from __future__ import annotations

import logging
import warnings
from importlib.util import find_spec
from pathlib import Path

# Backend "Agg" = non-interactive. Não abre janela, só renderiza em arquivo.
# Tem que ser SETADO antes de importar pyplot, senão não pega.
# docs: https://matplotlib.org/stable/users/explain/figure/backends.html
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from bcb import sgs
from scipy import stats   # acessa stats.norm, stats.jarque_bera, stats.skew, stats.kurtosis

from statsmodels.graphics.gofplots import qqplot
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

#  testes estatísticos sobre os resíduos do modelo:
# acorr_ljungbox -> ainda sobrou autocorrelação nos resíduos?
# docs: https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.acorr_ljungbox.html
#
# het_arch> "a variância do resíduo varia no tempo? (clusters de
#                      volatilidade)"
#       docs: https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.het_arch.html
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch

# STL = Seasonal-Trend decomposition using Loess. Algoritmo que separa uma
# série em 3 componentes (tendência + sazonalidade + resíduo). Bom para
# visuals antes de modelar.
# docs: https://www.statsmodels.org/stable/generated/statsmodels.tsa.seasonal.STL.html
# ideia: https://otexts.com/fpp3/stl.html
from statsmodels.tsa.seasonal import STL

# A classe que estima modelos sarima. O "X" no final indica que ela aceita
# variáveis exógenas 
# docs: https://www.statsmodels.org/stable/generated/statsmodels.tsa.statespace.sarimax.SARIMAX.html
# teoria: https://otexts.com/fpp3/seasonal-arima.html
from statsmodels.tools.sm_exceptions import (
    ConvergenceWarning,
    InterpolationWarning,
    ValueWarning,
)
from statsmodels.tsa.statespace.sarimax import SARIMAX, SARIMAXResults

# Dois testes de estacionariedade com hipóteses invertidas:
#   adfuller (ADF):  H0 = tem raiz unitária (não-estacionária)
#                    rejeitar H0 (p < 0.05) = estacionária
#       docs: https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.adfuller.html
#
#    kpss:            H0 = é estacionária
#                    NÃO rejeitar H0 = estacionária. Usar os dois juntos é usado como dupla confirmacao
#                    
#       docs: https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.kpss.html
# idea: https://otexts.com/fpp3/stationarity.html#unit-root-tests
from statsmodels.tsa.stattools import adfuller, kpss

# AutoARIMA é uma busca automática da melhor ordem (p,d,q,P,D,Q) por AICc.
# docs StatsForecast: https://nixtlaverse.nixtla.io/statsforecast/src/core/core.html
# docs AutoARIMA:     https://nixtlaverse.nixtla.io/statsforecast/src/core/models.html#autoarima


warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=InterpolationWarning)
warnings.filterwarnings("ignore", category=ValueWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning, module="statsmodels")


logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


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
        # Fallback: aplica só os rcParams essenciais s/ seaborn
        plt.rcParams.update(
            {
                "figure.figsize": (12, 4.5),
                "axes.spines.top": False,
                "axes.spines.right": False,
                "font.size": 11,
            }
        )


INSPER_RED = "#E50505"
INSPER_LARANJA = "#F89D49"
INSPER_CREME = "#FFCFA2"
INSPER_PRETO = "#000000"


FIGS_DIR = Path(__file__).resolve().parent / "figs"
FIGS_DIR.mkdir(exist_ok=True)


def header(titulo: str, char: str = "=", width: int = 72) -> None:
    logger.info("")
    logger.info(char * width)
    logger.info(titulo)
    logger.info(char * width)


def salvar_figura(
    fig: plt.Figure, nome_arquivo: str, autofmt_xdate: bool = False
) -> None:
    """Salva a img em FIGS_DIR
    """
    caminho = FIGS_DIR / nome_arquivo
    if autofmt_xdate:
        fig.autofmt_xdate()
    fig.savefig(
        caminho,
        dpi=130,
        bbox_inches="tight",
        pad_inches=0.4,       
        facecolor="white",     
    )
    plt.close(fig)
    logger.info(f"        => salvo em figs/{nome_arquivo}")


def explicar_grafico(titulo: str, *paragrafos: str) -> None:
    """Dados do chart printados antes dele ser gerado
    """
    largura = 72
    logger.info("")
    logger.info(f"[CHART] {titulo}")
    logger.info("-" * largura)
    for p in paragrafos:
        logger.info(p)
    logger.info("-" * largura)

def bcb_serie(
    codigo: int,
    nome: str,
    start: str = "2003-01-01",
    end: str | None = None,
) -> pd.Series:
    """Baixa uma série temporal do SGS/BCB e devolve uma pd.Series mensal.

        Toda série do BCB tem um código numérico (ex.: 433 = IPCA, 24363 =
        IBC-Br). Esse wrapper recebe o código, baixa via API e monta uma
        Series com índice de datas regular (frequência mensal "MS") e sem
        missing
    """
    # Chamada HTTP à API do BCB
    df = sgs.get({nome: codigo}, start=start, end=end)

    # extrai a coluna como Series
    # garante tipo numérico (a API às vezes manda string)
    # sort_index()   -> ordena por data (defensivo)
    s = df[nome].astype(float).sort_index()

    # cast DatetimeIndex 
    s.index = pd.to_datetime(s.index)

    # força frequência mensal "Month Start" + cria índice + .interpolate() -> NaN preenchido por interpolação linear entre vizinho
    s = s.asfreq("MS")
    n_buracos = int(s.isna().sum())
    if n_buracos > 0:
        warnings.warn(
            f"[bcb_serie] {n_buracos} valor(es) faltante(s) na série '{nome}' "
            f"foram preenchidos por interpolação linear.",
            UserWarning,
            stacklevel=2,
        )
    s = s.interpolate()

    s.name = nome
    return s


def chart_serie(
    serie: pd.Series,
    titulo: str,
    nome_arquivo: str,
    cor: str = INSPER_RED,
    ylabel: str = "Valor",
) -> None:
    """Plota uma linha temporal e salva como PNG.
    """
    fig, ax = plt.subplots(figsize=(13, 5.5))
    ax.plot(serie, color=cor, lw=1.2)
    ax.axhline(
        serie.mean(),
        color=INSPER_PRETO,
        ls="--",
        alpha=0.6,
        label=f"média = {serie.mean():.2f}",
    )
    ax.set_title(titulo, fontweight="bold", pad=14)
    ax.set_xlabel("Tempo", labelpad=10)
    ax.set_ylabel(ylabel, labelpad=10)
    ax.legend(loc="best", frameon=False)
    salvar_figura(fig, nome_arquivo, autofmt_xdate=True)


def chart_acf(
    serie: pd.Series, titulo: str, nome_arquivo: str, lags: int = 48
) -> None:
    """Plota a ACF e salva como PNG.
    """
    fig, ax = plt.subplots(figsize=(13, 5.5))
    plot_acf(
        serie.dropna(),  # ACF aparentemente n pode receber NaN
        lags=lags,
        zero=False,  # esconde lag 0 
        ax=ax,
        color=INSPER_PRETO,
        vlines_kwargs={"colors": INSPER_PRETO},
    )
    ax.set_title(f"ACF — {titulo}", fontweight="bold", pad=14)
    ax.set_xlabel("Lag (defasagem em meses)", labelpad=10)
    ax.set_ylabel("Autocorrelação", labelpad=10)
    salvar_figura(fig, nome_arquivo)


def chart_pacf(
    serie: pd.Series, titulo: str, nome_arquivo: str, lags: int = 48
) -> None:
    """Plota a PACF e salva como PNG.
    """
    fig, ax = plt.subplots(figsize=(13, 5.5))
    plot_pacf(
        serie.dropna(),
        lags=lags,
        zero=False,
        # method="ywm" = Yule-Walker modified
        # Evita o warning por ser uma série pequena
        method="ywm",
        ax=ax,
        color=INSPER_PRETO,
        vlines_kwargs={"colors": INSPER_PRETO},
    )
    ax.set_title(f"PACF — {titulo}", fontweight="bold", pad=14)
    ax.set_xlabel("Lag (defasagem em meses)", labelpad=10)
    ax.set_ylabel("Autocorrelação parcial", labelpad=10)
    salvar_figura(fig, nome_arquivo)


def chart_componente_stl(
    componente: pd.Series,
    nome: str,
    cor: str,
    nome_arquivo: str,
    centrar_em_zero: bool = False,
) -> None:
    """Plota um componente da decomposição STL e salva como PNG.
    """
    fig, ax = plt.subplots(figsize=(13, 4.5))
    ax.plot(componente, color=cor, lw=1.1)
    if centrar_em_zero:
        ax.axhline(0, color="gray", ls="--", alpha=0.5)
    ax.set_title(nome, fontweight="bold", pad=14)
    ax.set_xlabel("Tempo", labelpad=10)
    ax.set_ylabel(nome, labelpad=10)
    salvar_figura(fig, nome_arquivo, autofmt_xdate=True)


def decompor_stl(serie: pd.Series, period: int = 12, titulo: str = "") -> None:
    """Decomposição STL em tendência + sazonalidade + resíduo
    
    A idéia é visualizar cada componente e ver se faz sentido
     1) aplicar diferença regular (d=1).
     2) aplicar diferença sazonal (D=1) se houver sazonal estável, 
    
    doc: https://www.statsmodels.org/stable/generated/statsmodels.tsa.seasonal.STL.html
    """
    res = STL(serie, period=period, robust=True).fit()
    sufixo = f" - {titulo}" if titulo else ""

    explicar_grafico(
        f"STL: Observado{sufixo}",
        "É a série original, repetida aqui só pra vc comparar visualmente",
        "com os 3 componentes que vêm a seguir. Pergunta-chave: olhando",
        "esse gráfico, dá pra enxergar tendência? E sazonalidade? Os",
        "próximos 3 PNGs vão ISOLAR cada coisa.",
    )
    chart_componente_stl(
        serie, f"Observado{sufixo}", INSPER_RED, "03a_stl_observado.png"
    )

    explicar_grafico(
        f"STL: Tendência{sufixo}",
        "É o componente de longo prazo da série, depois de remover ruído",
        "e sazonalidade. Se essa linha SOBE ou DESCE consistentemente, há",
        "tendência -> isso justifica usar d>=1 no SARIMA (diferenciação",
        "regular para remover a tendência).",
        "Quebras visíveis aqui (queda em 2009, 2015, 2020) refletem crises.",
    )
    chart_componente_stl(
        res.trend, f"Tendência{sufixo}", INSPER_LARANJA, "03b_stl_tendencia.png"
    )

    explicar_grafico(
        f"STL: Sazonalidade{sufixo}",
        "É o padrão que se REPETE a cada 12 meses (period=12). Oscila em",
        "torno de zero por construção. A AMPLITUDE (distância pico-vale)",
        "diz quão forte é a sazonalidade. Se vc vê um padrão limpo de altos",
        "e baixos repetindo ano após ano -> justifica D>=1 (dif. sazonal).",
    )
    chart_componente_stl(
        res.seasonal,
        f"Sazonalidade (período = {period}){sufixo}",
        INSPER_CREME,
        "03c_stl_sazonalidade.png",
        centrar_em_zero=True,
    )

    explicar_grafico(
        f"STL: Resíduo{sufixo}",
        "É o que sobra depois de remover tendência e sazonalidade. Se o",
        "STL tá fazendo um bom trabalho, o resíduo deve PARECER RUÍDO, sem",
        "padrão visível. Se vc ainda enxerga tendência ou ciclos aqui, a",
        "decomposição não capturou tudo (ou a série é complicada demais",
        "pra um modelo aditivo simples).",
    )
    chart_componente_stl(
        res.resid,
        f"Resíduo{sufixo}",
        INSPER_PRETO,
        "03d_stl_residuo.png",
        centrar_em_zero=True,
    )


def chart_serie_diferenciada(
    serie_d: pd.Series, label_diff: str, descricao: str, nome_arquivo: str
) -> None:
    """Plota uma série diferenciada e salva como PNG

    A idéia é q série estacionária deve oscilar em torno de zero, s/ deriva, c/
    amplitude relativamente constante
    """
    fig, ax = plt.subplots(figsize=(13, 5.0))
    ax.plot(serie_d, color=INSPER_LARANJA, lw=1.1)
    ax.axhline(0, color="gray", ls="--", alpha=0.5)
    ax.set_title(f"{label_diff}   —   {descricao}", fontweight="bold", pad=14)
    ax.set_xlabel("Tempo", labelpad=10)
    ax.set_ylabel("Variação", labelpad=10)
    salvar_figura(fig, nome_arquivo, autofmt_xdate=True)


def teste_estac(serie: pd.Series, nome: str) -> None:
    """Roda ADF + KPSS em uma série 

    Intuição do ADF:
        Estima Y_t = alpha + beta * Y_{t-1} + ... + epsilon_t e testa se
        beta = 1 (random walk, raiz unitária) ou beta < 1 (puxa para a
        média, estacionária).
    """
    logger.info(f"[{nome}]")

    # autolag="AIC" deixa o teste decidir sozinho qtos lags incluir na
    # regressão auxiliar via AIC.
    # return é uma tupla (stat, pvalor, lags_usados, n_obs, valores_críticos, ic).
    adf = adfuller(serie.dropna(), autolag="AIC")
    adf_stat, adf_p, adf_lags = adf[0], adf[1], adf[2]
    adf_critico_5pct = adf[4]["5%"]
    logger.info(f"  ADF  : stat = {adf_stat:+.3f} | p-valor = {adf_p:.4f} | lags = {adf_lags}")

    veredito_adf = (
        "REJEITA H0 -> estacionária (BOM)"
        if adf_p < 0.05
        else "Não rejeita H0 -> raiz unitária (ainda precisa diferenciar)"
    )
    logger.info(f"          veredito : {veredito_adf}")
    logger.info(
        f"          intuição : stat {adf_stat:+.3f} vs. crítico 5% "
        f"{adf_critico_5pct:+.3f}; p={adf_p:.4f} é a prob. de ver esse stat"
    )
    logger.info("                     se H0 fosse verdade. Quanto MENOR, mais forte a evidência.")

    # kpss com regression="c" testa estacionariedade em torno de uma
    # constance (média não-zero). Pra testar em torno de tendência linear,
    # usaria regression="ct".
    kp = kpss(serie.dropna(), regression="c", nlags="auto")
    kp_stat, kp_p = kp[0], kp[1]
    logger.info(f"  KPSS : stat = {kp_stat:+.3f} | p-valor = {kp_p:.4f}")
    veredito_kpss = (
        "REJEITA H0 -> NÃO estacionária (RUIM)"
        if kp_p < 0.05
        else "Não rejeita H0 -> estacionária (BOM)"
    )
    logger.info(f"          veredito : {veredito_kpss}")

    # Conclusão combinada dos dois testes 
    if adf_p < 0.05 and kp_p >= 0.05:
        combinado = "ADF e KPSS CONCORDAM: série é estacionária."
    elif adf_p >= 0.05 and kp_p < 0.05:
        combinado = "ADF e KPSS CONCORDAM: série NÃO é estacionária. Diferenciar."
    else:
        combinado = (
            "Testes DISCORDAM (zona cinza). Olhar mais lags ou tentar log-transform."
        )
    logger.info(f"  >>> {combinado}")
    logger.info("")


def varredura_adf(
    serie: pd.Series, nome: str, lags_grid: tuple[int, ...] = (0, 4, 8, 12)
) -> None:
    """Roda o ADF várias vezes com maxlag fixo e exibe os resultados.

    A idéia é q o p-valor da ADF é sensível ao n. de lags incluídos na regressão
        Se c/ 4 lags ele rejeita H0 mas com 12 ele não rejeita,
        a conclusão ñ é muito robsuta

        Se a coluna p-valor ficar toda abaixo de 0.05, daí 
        + robusta. Se variar muito entre os k, talvez investigar + (suspicious)
    """
    logger.info(f"[{nome}] varredura ADF (regression='c', autolag=None)")
    logger.info(f"  {'maxlag':>7} | {'stat':>9} | {'p-valor':>8} | veredito (5%)")
    pvalores = []
    for k in lags_grid:
        # autolag=None + maxlag=k força exatamente k lags. Se passasse
        # autolag, ele ignoraria o maxlag.
        adf = adfuller(serie.dropna(), maxlag=k, autolag=None, regression="c")
        pvalores.append(adf[1])
        veredito = "estac." if adf[1] < 0.05 else "n.estac."
        logger.info(
            f"  {k:>7d} | {adf[0]:>+9.3f} | {adf[1]:>8.4f} | {veredito}"
        )
    # muda dependendo do maxlag? sim = frágil
    todos_estac = all(p < 0.05 for p in pvalores)
    todos_nao = all(p >= 0.05 for p in pvalores)
    if todos_estac:
        logger.info("  >>> Robusto: TODOS os maxlag rejeitam H0 -> estacionária.")
    elif todos_nao:
        logger.info("  >>> Robusto: NENHUM maxlag rejeita H0 -> precisa diferenciar.")
    else:
        logger.info("  >>> FRÁGIL: conclusão depende do maxlag. Tomar cuidado.")
    logger.info("")


def chart_residuos_no_tempo(resid: pd.Series, nome_arquivo: str) -> None:
    """Resíduos plotados em sequência temporal."""
    fig, ax = plt.subplots(figsize=(13, 5.0))
    ax.plot(resid, color=INSPER_RED, lw=0.9)
    ax.axhline(0, color="gray", ls="--", alpha=0.5)
    ax.set_title("Resíduos no tempo", fontweight="bold", pad=14)
    ax.set_xlabel("Tempo", labelpad=10)
    ax.set_ylabel("Resíduo", labelpad=10)
    salvar_figura(fig, nome_arquivo, autofmt_xdate=True)


def chart_residuos_histograma(resid: pd.Series, nome_arquivo: str) -> None:
    """Histograma dos resíduos com a curva da normal sobreposta"""
    fig, ax = plt.subplots(figsize=(9, 5.5))
    # density=True normaliza o histograma pra área 1 -> dá pra comparar
    # diretamente com a densidade normal 
    ax.hist(
        resid,
        bins=30,
        density=True,
        color=INSPER_LARANJA,
        edgecolor=INSPER_PRETO,
        alpha=0.7,
        label="Resíduos",
    )
    # curva normal usando média e desvio dos resíduos
    x = np.linspace(resid.min(), resid.max(), 200)
    ax.plot(
        x,
        stats.norm.pdf(x, resid.mean(), resid.std()),
        color=INSPER_RED,
        lw=2,
        label="Normal teórica",
    )
    ax.set_title("Histograma dos resíduos vs. normal", fontweight="bold", pad=14)
    ax.set_xlabel("Valor do resíduo", labelpad=10)
    ax.set_ylabel("Densidade", labelpad=10)
    ax.legend(frameon=False)
    salvar_figura(fig, nome_arquivo)


def chart_residuos_qq(resid: pd.Series, nome_arquivo: str) -> None:
    """Q-Q plot: quantis empíricos vs. quantis teóricos da normal."""
    fig, ax = plt.subplots(figsize=(7, 7))
    # line='45' desenha a diagonal y=x; fit=True padroniza pelos quantis
    # da normal estimada com média e variância dos resíduos.
    qqplot(
        resid,
        line="45",
        fit=True,
        ax=ax,
        markerfacecolor=INSPER_RED,
        markeredgecolor=INSPER_RED,
        alpha=0.7,
    )
    ax.set_title("Q-Q plot dos resíduos vs. normal", fontweight="bold", pad=14)
    ax.set_xlabel("Quantis teóricos (normal padrão)", labelpad=10)
    ax.set_ylabel("Quantis empíricos (resíduos)", labelpad=10)
    salvar_figura(fig, nome_arquivo)


def diagnostico_residuos(modelo: SARIMAXResults) -> None:
    """Avalia se os resíduos do modelo são "ruído branco"

    Idéia: Se um sarima capturou a estrutura dinâmica dos dados, os resíduos
    e_t = Y_t - Y_t_chapeu devem ser:
        - sem autocorrelação (Ljung-Box n rejeita)
        - com variância constante (arch-lmnão rejeita)
        - aproximadamente normais (Jarque-Bera não rejeita; aparentemente
        outliers afetam bastante)

    Se algum desses falhar, o modelo n está mto bom.

    Docs:
    acorr_ljungbox : https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.acorr_ljungbox.html
    het_arch       : https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.het_arch.html
    jarque_bera    : https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.jarque_bera.html
    """
    # Pega os resíduos descartando os primeiros loglikelihood_burn valores
    # Os 1o's resíduos do filtro de Kalman aparentemente não são confiáveis
    # Mas o próprio modelo já informa qtos descartar
    resid = modelo.resid.iloc[modelo.loglikelihood_burn :]

    explicar_grafico(
        "Diagnóstico 1/4: Resíduos no tempo",
        "Cada ponto é o erro do modelo num período: e_t = Y_t - previsão.",
        "O que esperar de um modelo + robusto:",
        "  - oscilação aleatória em torno de zero",
        "  - amplitude (variância) constante ao longo do tempo",
        "  - sem 'clusters' visíveis de variância (períodos mtos estaveis seguidos",
        "  - períodos agitados sugerem heterocedasticidade -> GARCH)",
        "Outliers isolados = investigar",
    )
    chart_residuos_no_tempo(resid, "07a_residuos_tempo.png")

    explicar_grafico(
        "Diagnóstico 2/4: Histograma vs. normal",
        "Compara a distribuição dos resíduos (barras) c/ a curva",
        "de uma normal (linha vermelha) c/ mesma média e desvio.",
        "A idéia é:",
        "  - barras encostando na curva -> resíduos quase normais",
        "  - caudas maiores (barras acima da curva nos extremos) ->",
        "    distribuição leptocúrtica",
        "  - assimetria visível (mais peso de um lado) -> modelo enviesado",
    )
    # Dps dar uma olhada nisso:
    # https://ensaiosenotas.com/2012/06/19/assimetria-e-curtose-as-formas-da-distribuicao/
    chart_residuos_histograma(resid, "07b_residuos_histograma.png")

    explicar_grafico(
        "Diagnóstico 3/4: Q-Q plot",
        "Quantis empíricos dos resíduos (eixo Y) vs quantis teóricos",
        "de uma normal padronizada (eixo X). A linha diagonal vermelha é",
        "y=x: pontos sobre ela = perfeitamente normal.",
        "Como ler:",
        "  - pontos no MEIO encostam na linha -> centro da distribuição é OK",
        "  - pontos nos EXTREMOS afastando da linha (curva em S) -> caudas",
        "    pesadas; previsões com IC 95% serão otimistas demais",
        "  - desvio sistemático para cima ou para baixo -> assimetria",
    )
    chart_residuos_qq(resid, "07c_residuos_qq.png")

    explicar_grafico(
        "Diagnóstico 4/4: ACF dos resíduos",
        "Esse é o teste mais importante: se o sarima capturou tudo, os",
        "resíduos não devem ter autocorrelação, ou seja, todas as barras",
        "devem ficar dentro da banda de confiança 95%.",
        "Se sobrar pico em algum lag (ex: em 12, 24 sazonais),",
        "o modelo está mal especificado",
    )
    chart_acf(resid, "Resíduos do modelo", "07d_residuos_acf.png", lags=36)

    # Tests
    header("testes dos resíduos")

    # LJUNG-BOX em 3 horizontes (1, 2, 3 anos = lags 12, 24, 36)
    # Intuição: em vez de testar se a ACF do resíduo no lag k é zero
    # individualmente, testa junto se as primeiras k autocorrelações
    # são todas zero.
    # H0: resíduos = ruído branco
    lb = acorr_ljungbox(resid, lags=[12, 24, 36], return_df=True)
    logger.info("\nLjung-Box (H0: sem autocorrelação) -- rejeitar é RUIM")
    logger.info(lb.round(4))
    # linha por linha
    for lag, p in zip(lb.index, lb["lb_pvalue"], strict=True):
        veredito = "OK (sem autocorrelação)" if p >= 0.05 else "RUIM (sobrou padrão)"
        logger.info(f"   lag {int(lag):>2d}: p = {p:.4f}  ->  {veredito}")

    # ARCH-LM(12).
    # Intuição: regride e_t^2 contra e_{t-1}^2, ..., e_{t-12}^2. Se os
    # quadrados dos resíduos são autocorrelacionados, há cluster de
    # volatilidade (períodos agitados seguem agitados). H0: sem ARCH.
    # Se rejeitar, o sarima tá ok, mas vc precisa de um GARCH na
    # variância pra uma previsão melhor
    # A função devolve 4 valores; usando aqui só os 2 primeiros
    arch_stat, arch_p, _, _ = het_arch(resid, nlags=12)
    logger.info(f"\nARCH-LM(12) : stat = {arch_stat:.3f} | p-valor = {arch_p:.4f}")
    if arch_p < 0.05:
        logger.info(
            "          >>> heterocedasticidade detectada (clusters de volatilidade)."
        )
        logger.info("              Ação: considerar modelar a variância com GARCH.")
    else:
        logger.info("          >>> sem evidência de ARCH. Variância tá estável, ok.")

    # JARQUE-BERA: combina assimetria + curtose dos resíduos numa só
    # estatística (segue chi-quadrado_2 sob H0).
    # H0: resíduos são normais. 
    # Outliers afetam, nesse caso IC da previsão pode ser otimista demais
    jb_stat, jb_p = stats.jarque_bera(resid)
    skew = stats.skew(resid)        # assimetria
    kurt = stats.kurtosis(resid)    # curtose em excesso (normal = 0)
    logger.info(f"\nJarque-Bera : stat = {jb_stat:.3f} | p-valor = {jb_p:.4f}")
    logger.info(f"              assimetria = {skew:+.3f}  (normal: 0)")
    logger.info(f"              curtose excesso = {kurt:+.3f}  (normal: 0; >0 = caudas pesadas)")
    if jb_p < 0.05:
        logger.info("          >>> resíduos não normais (cauda pesada ou assimetria).")
        logger.info("              Implicação: os IC 95% das previsões são otimistas demais.")
    else:
        logger.info("          >>> compatível com normalidade.")
    logger.info("")


def confirmar_com_autoarima(serie: pd.Series, nome: str = "y") -> None:
    """Roda AutoARIMA como validação cruzada da escolha manual.

    Como o AutoARIMA funciona:
        1. Decide d e D via testes de raiz unitária.
        2. Faz busca em grade restrita sobre p, q, P, Q.
        3. Escolhe a combinação com menor AICc (AIC corrigido para
           amostras pequenas).

    Docs:
    AutoARIMA      : https://nixtlaverse.nixtla.io/statsforecast/src/core/models.html#autoarima
    Algoritmo HK   : https://www.jstatsoft.org/article/view/v027i03
    """
    if find_spec("statsforecast") is None:
        logger.info("statsforecast não instalado - pulando confirmação automática.")
        logger.info("Para habilitar: pip install statsforecast\n")
        return

    from statsforecast import StatsForecast
    from statsforecast.models import AutoARIMA

    # statsforecast espera DataFrame 
    #   unique_id (id da série), ds (date stamp), y (valor).
    df = (
        serie.rename(nome)
        .reset_index()
        .rename(columns={serie.index.name or "index": "ds"})
    )
    df["unique_id"] = "serie"
    df = df[["unique_id", "ds", nome]].rename(columns={nome: "y"})

    sf = StatsForecast(models=[AutoARIMA(season_length=12)], freq="MS")
    sf.fit(df=df)

    # sf.fitted_ é array bidimensional (séries x modelos)
    modelo = sf.fitted_[0, 0].model_
    logger.info("\nAutoARIMA (statsforecast) - ordem selecionada:")
    # A tupla (p, q, P, Q, s, d, D)
    logger.info(f"  arma   = {modelo.get('arma')}   # (p, q, P, Q, s, d, D)")
    logger.info(f"  AICc   = {modelo.get('aicc'):.2f}")
    logger.info(f"  loglik = {modelo.get('loglik'):.2f}")


def chart_previsao(
    serie_observada: pd.Series,
    media: pd.Series,
    ic: pd.DataFrame,
    titulo: str,
    nome_arquivo: str,
    janela_observada: int = 60,
) -> None:
    """Plota observado recente + previsão pontual + faixa do IC 95%
    """
    fig, ax = plt.subplots(figsize=(13, 5.5))
    serie_observada.iloc[-janela_observada:].plot(
        ax=ax, color=INSPER_PRETO, lw=1.2, label="Observado"
    )
    media.plot(ax=ax, color=INSPER_RED, lw=2.2, label="Previsão (média)")
    # fill_between pinta uma faixa entre dois limites: limite
    # inferior (coluna 0 do DF de IC) e superior (col 1).
    ax.fill_between(
        ic.index,
        ic.iloc[:, 0],
        ic.iloc[:, 1],
        color=INSPER_RED,
        alpha=0.15,
        label="IC 95%",
    )
    ax.set_title(titulo, fontweight="bold", pad=14)
    ax.set_xlabel("Tempo", labelpad=10)
    ax.set_ylabel("Valor", labelpad=10)
    ax.legend(frameon=False, loc="best")
    salvar_figura(fig, nome_arquivo, autofmt_xdate=True)


def main() -> None:
    """Pipeline completo: download -> exploração -> identificação -> diagnóstico.
    """
    setup_plotting()

    # download
    header("PASSO 1: download da série")
    ibc = bcb_serie(24363, "ibc_br_sa_nao", start="2003-01-01")
    logger.info("Série   : IBC-Br sem ajuste sazonal (SGS 24363)")
    logger.info(f"Período : {ibc.index.min().date()} -> {ibc.index.max().date()}")
    logger.info(f"N obs   : {len(ibc)}")
    logger.info(f"Figuras : todas vão pra {FIGS_DIR}")

    # Charts
    header("PASSO 2: olhar a série e sua estrutura de autocorrelação")

    explicar_grafico(
        "Série bruta (nível)",
        "É o IBC-Br original. O que olhar:",
        "  - há TENDÊNCIA? (linha sobe ou desce no longo prazo)",
        "  - há SAZONALIDADE? (padrão repetindo a cada 12 meses)",
        "  - há QUEBRAS estruturais? (mudanças bruscas em 2008, 2015, 2020)",
        "  - a VARIÂNCIA parece constante? (oscilações de tamanho similar)",
        "Esperamos ver tendência crescente clara, com vales nas crises.",
    )
    chart_serie(ibc, "IBC-Br - nível", "02a_serie_nivel.png", ylabel="Índice")

    explicar_grafico(
        "ACF do nível",
        "Mostra quanto a série de hoje se correlaciona com seus passados.",
        "Em série com tendência (não-estacionária), as barras decaem MUITO",
        "LENTAMENTE e ficam fora da banda por dezenas de lags. Essa é a",
        "'assinatura' clássica de RAIZ UNITÁRIA -> precisa diferenciar.",
    )
    chart_acf(ibc, "IBC-Br nível", "02b_acf_nivel.png", lags=48)

    explicar_grafico(
        "PACF do nível",
        "Mede correlação direta com cada lag, controlando os intermediários.",
        "Em série com raiz unitária: spike GIGANTE no lag 1 (próximo de 1)",
        "e quase nada nos demais. Reforça o diagnóstico de não-estacionária.",
    )
    chart_pacf(ibc, "IBC-Br nível", "02c_pacf_nivel.png", lags=48)

    # Decomposição
    header("PASSO 3: decomposição STL em tendência + sazonalidade + resíduo")
    decompor_stl(ibc, period=12, titulo="IBC-Br")

    # Diferenciação
    header("PASSO 4: diferenciação para remover tendência e sazonalidade")

    ibc_d1 = ibc.diff().dropna()
    ibc_d12 = ibc.diff(12).dropna()
    ibc_d1_12 = ibc.diff().diff(12).dropna()

    explicar_grafico(
        "Remove tendência linear. Cada ponto é a variação de um mês pro",
        "seguinte. Se a tendência fosse perfeitamente linear, esse gráfico",
        "já oscilaria estável em torno de uma constante.",
        "Aqui ainda deve sobrar sazonalidade visível (ondas de 12 meses).",
    )
    chart_serie_diferenciada(
        ibc_d1,
        r"$\Delta Y_t$",
        "1ª diferença regular",
        "04a_diff_regular.png",
    )

    explicar_grafico(
        "Remove sazonalidade estável. Cada ponto é a variação em relação",
        "ao msm mês do ano anterior. Aqui ainda deve sobrar a tendência",
        "de longo prazo (a série deve ter média != 0 ou deriva visível).",
    )
    chart_serie_diferenciada(
        ibc_d12,
        r"$\Delta_{12} Y_t$",
        "1ª diferença sazonal",
        "04b_diff_sazonal.png",
    )

    explicar_grafico(
        "Aplica AS DUAS diferenças. Remove tendência E sazonalidade.",
        "Essa é a versão que esperamos ser ESTACIONÁRIA: oscila em torno",
        "de zero, sem deriva, com amplitude relativamente constante.",
        "Outliers nas crises (2009, 2020) são esperados; o resto deve",
        "parecer ruído.",
    )
    chart_serie_diferenciada(
        ibc_d1_12,
        r"$\Delta\,\Delta_{12} Y_t$",
        "dif. regular + sazonal (estacionária?)",
        "04c_diff_regular_sazonal.png",
    )

    # Tests
    header("PASSO 5: testes formais (ADF + KPSS)")
    logger.info("")
    logger.info("Esperado:")
    logger.info("  - Nível            : ADF NÃO rejeita | KPSS rejeita -> não-estac.")
    logger.info("  - Y_t              : ADF rejeita     | KPSS NÃO rej. -> estacionária")
    logger.info("")
    teste_estac(ibc, "Y_t (nível)")
    teste_estac(ibc_d1, "Delta Y_t (1a diferença)")
    teste_estac(ibc_d12, "Delta12 Y_t (diferença sazonal)")
    teste_estac(ibc_d1_12, "Delta Delta12 Y_t (regular + sazonal)")

    logger.info("Robustez do ADF: o p-valor depende do número de lags na regressão")
    logger.info("auxiliar. Se ele NÃO MUDA quando variamos 'maxlag', a conclusão é")
    logger.info("sólida. Vamos varrer maxlag em (0, 4, 8, 12):\n")
    varredura_adf(ibc, "Y_t (nível)")
    varredura_adf(ibc_d1_12, "Delta Delta12 Y_t")


    #  Box-Jenkins
    header("PASSO 6: identificação Box-Jenkins (ACF/PACF da série diferenciada)")

    explicar_grafico(
        "ACF da série diferenciada",
        "Agora que a série é estacionária, a ACF/PACF tem significado",
        "diferente: serve para escolher q (parte MA não-sazonal) e Q",
        "(parte MA sazonal).",
        "REGRA PRÁTICA:",
        "  - pico isolado no lag 1 e nada depois -> q = 1",
        "  - pico isolado no lag 12 e nada depois -> Q = 1 (sazonal)",
        "  - pico em 1 e 12 simultâneos -> SARIMA(0,1,1)(0,1,1)_12",
        "    (o famoso 'airline model' de Box & Jenkins)",
    )
    chart_acf(
        ibc_d1_12,
        r"$\Delta\,\Delta_{12}$ IBC-Br",
        "06a_acf_diff.png",
        lags=48,
    )

    explicar_grafico(
        "PACF da série diferenciada",
        "Serve para escolher p (AR não-sazonal) e P (AR sazonal).",
        "REGRA PRÁTICA:",
        "  - pico isolado no lag 1 e nada depois -> p = 1",
        "  - pico isolado no lag 12 -> P = 1",
        "  - decaimento gradual (sem spikes isolados) -> não precisa de AR",
        "    (o modelo é só MA, regular e sazonal)",
    )
    chart_pacf(
        ibc_d1_12,
        r"$\Delta\,\Delta_{12}$ IBC-Br",
        "06b_pacf_diff.png",
        lags=48,
    )

    # Lista de candidatos (p, d, q, P, D, Q).
    # Mantemos d=1, D=1 fixos (já decididos pelos testes).
    # Variamos p, q, P, Q para ver se vale a pena adicionar termos.
    candidatos = [
        (0, 1, 1, 0, 1, 1),  # hipótese
        (1, 1, 1, 0, 1, 1),  # AR(1) regular
        (0, 1, 1, 1, 1, 1),  # SAR(1) sazonal
        (1, 1, 0, 0, 1, 1),  # troca MA por AR na parte regular
    ]

    # Loop: estima cada candidato, coleta AIC e BIC.
    # docs SARIMAX: https://www.statsmodels.org/stable/generated/statsmodels.tsa.statespace.sarimax.SARIMAX.html
    resultados = []
    for p, d, q, P, D, Q in candidatos:
        fit = SARIMAX(
            ibc,
            order=(p, d, q),
            seasonal_order=(P, D, Q, 12),
            # Aparentemente isso ajuda a convergência.
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit(disp=False)  # disp=False esconde output do otimizador
        resultados.append(
            {
                "order": f"({p},{d},{q})({P},{D},{Q})_12",
                "AIC": fit.aic,
                "BIC": fit.bic,
            }
        )

    tabela = pd.DataFrame(resultados).sort_values("AIC").reset_index(drop=True)
    logger.info("\nComparação de candidatos (ordenado por AIC, menor = melhor):")
    logger.info(f"{tabela.to_string(index=False)}\n")

    # Interpretação dos números: quem ganhou e por quanto?
    melhor_aic = tabela.iloc[0]
    pior_aic = tabela.iloc[-1]
    delta_aic = pior_aic["AIC"] - melhor_aic["AIC"]
    logger.info("Interpretação:")
    logger.info(f"  - melhor por AIC : {melhor_aic['order']}  (AIC = {melhor_aic['AIC']:.2f})")
    logger.info(f"  - pior   por AIC : {pior_aic['order']}  (AIC = {pior_aic['AIC']:.2f})")
    logger.info(f"  - gap (pior-melhor) = {delta_aic:.2f}")
    # Regra de bolso (Burnham & Anderson): ΔAIC<2 = equivalentes; 4-7 =
    # diferença "considerável"; >10 = um modelo é claramente superior.
    if delta_aic < 2:
        leitura = "todos os candidatos são praticamente equivalentes (ΔAIC<2)."
    elif delta_aic < 7:
        leitura = "diferença considerável: vale ficar com o melhor."
    else:
        leitura = "diferença GRANDE: o melhor modelo é claramente superior."
    logger.info(f"  >>> {leitura}")
    logger.info("  (Regra de Burnham & Anderson: ΔAIC<2 ~ equivalentes; >10 = decisivo)\n")

    # Confirmação cruzada pelo auto arima
    confirmar_com_autoarima(ibc, nome="ibc")

    # Estima o modelo final escolhido
    header("MODELO FINAL: SARIMA(0,1,1)(0,1,1)_12 - airline model")
    modelo = SARIMAX(
        ibc,
        order=(0, 1, 1),
        seasonal_order=(0, 1, 1, 12),
        enforce_stationarity=False,
        enforce_invertibility=False,
    ).fit(disp=False)
    logger.info(modelo.summary())

    # Ambos devem ser negativos e significativos 
    logger.info("")
    logger.info("Interpretação dos coeficientes:")
    params = modelo.params
    pvalues = modelo.pvalues
    for nome_param in ["ma.L1", "ma.S.L12"]:
        if nome_param in params.index:
            coef = params[nome_param]
            pval = pvalues[nome_param]
            sig = "SIGNIFICATIVO" if pval < 0.05 else "NÃO significativo"
            tipo = "regular (curto prazo)" if "S" not in nome_param else "sazonal (12 meses)"
            logger.info(
                f"  {nome_param:>10s} = {coef:+.4f}  (p={pval:.4f})  -> {sig}, MA {tipo}"
            )
    logger.info(f"  log-likelihood = {modelo.llf:.2f}   AIC = {modelo.aic:.2f}   BIC = {modelo.bic:.2f}")
    logger.info(f"  Sigma^2 (variância do erro) = {modelo.params.get('sigma2', float('nan')):.3f}")
    logger.info("  >>> coefs MA NEGATIVOS = padrão saudável do airline. Se algum")
    logger.info("      vier com p>0.05, o termo é dispensável (modelo simplifica).")

    # Diagnóstico dos resíduos
    header("PASSO 7: diagnóstico dos resíduos do modelo")
    diagnostico_residuos(modelo)

    # Previsão 12 meses à frente com IC 95%.
    header("BÔNUS: previsão 12 meses à frente")
    fcst = modelo.get_forecast(steps=12)
    media = fcst.predicted_mean       # ponto médio (a "previsão" propriamente)
    ic = fcst.conf_int(alpha=0.05)    # IC 95% (deixa 2.5% em cada cauda)

    # Tabela c/ IC mês a mês 
    tabela_fcst = pd.DataFrame(
        {
            "previsão": media.round(2),
            "IC inf 95%": ic.iloc[:, 0].round(2),
            "IC sup 95%": ic.iloc[:, 1].round(2),
            "amplitude IC": (ic.iloc[:, 1] - ic.iloc[:, 0]).round(2),
        }
    )
    tabela_fcst.index = tabela_fcst.index.strftime("%Y-%m")
    logger.info("\nPrevisão 12 meses à frente:")
    logger.info(tabela_fcst.to_string())

    # Previsão
    ultimo_obs = ibc.iloc[-1]
    primeira_prev = media.iloc[0]
    ultima_prev = media.iloc[-1]
    ic_h1 = ic.iloc[0, 1] - ic.iloc[0, 0]
    ic_h12 = ic.iloc[-1, 1] - ic.iloc[-1, 0]
    logger.info("")
    logger.info("Interpretação:")
    logger.info(f"  - último observado ({ibc.index[-1].strftime('%Y-%m')}) : {ultimo_obs:.2f}")
    logger.info(f"  - previsão h+1                         : {primeira_prev:.2f}")
    logger.info(f"  - previsão h+12                        : {ultima_prev:.2f}")
    var_pct = (ultima_prev / ultimo_obs - 1) * 100
    logger.info(f"  - variação prevista em 12 meses        : {var_pct:+.2f}%")
    logger.info(f"  - amplitude do IC95% em h+1            : {ic_h1:.2f}")
    logger.info(f"  - amplitude do IC95% em h+12           : {ic_h12:.2f}")
    razao = ic_h12 / ic_h1 if ic_h1 else float("nan")
    logger.info(f"  - razão IC(h+12)/IC(h+1)               : {razao:.2f}x")
    logger.info(f"  >>> a incerteza cresce ~{razao:.1f}x do mês 1 ao mês 12.")
    logger.info("      Isso é esperado: erros de previsão acumulam no horizonte.\n")

    explicar_grafico(
        "Previsão 12 meses à frente",
        "Linha cinza: últimos 60 meses observados (pra dar contexto).",
        "Linha vermelha: previsão pontual (média condicional do modelo).",
        "Faixa rosa: IC 95% - 95% de prob. do valor real cair na faixa,",
        "ASSUMINDO que o modelo tá certo e que os resíduos são normais.",
        "A faixa ALARGA com o horizonte: incerteza acumula no tempo.",
    )
    chart_previsao(
        ibc,
        media,
        ic,
        "IBC-Br - Previsão SARIMA(0,1,1)(0,1,1)_12",
        "08_previsao_12m.png",
        janela_observada=60,
    )

    # Mensagem final = "tudo terminou, vai pra pasta de figuras".
    logger.info("")
    logger.info("=" * 72)
    logger.info("PIPELINE COMPLETO. Abra a pasta abaixo pra ver todas as figuras:")
    logger.info(f"  {FIGS_DIR}")
    logger.info("=" * 72)

if __name__ == "__main__":
    main()
