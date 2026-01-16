# Modelo de Distribuições de Cauda Extra-Pesada para Risco de Mercado
# Autor: Luiz Tiago Wilcke
# Módulo: Gráficos de Risco

"""
Módulo para visualização de métricas de risco (VaR, ES, Backtesting).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy import stats
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configuracao.configuracao import (
    CORES, TAMANHO_FIGURA, TAMANHO_FIGURA_GRANDE, DPI_GRAFICOS,
    AUTOR, obter_caminho_grafico, formatar_numero
)

try:
    plt.style.use('seaborn-v0_8-whitegrid')
except:
    pass


class GraficosRisco:
    """
    Classe para geração de gráficos de métricas de risco.
    """
    
    def __init__(self, retornos: np.ndarray, datas: pd.DatetimeIndex = None,
                 nome_ativo: str = 'Ativo'):
        """
        Inicializa o gerador de gráficos.
        
        Args:
            retornos: Array de retornos
            datas: Índice de datas
            nome_ativo: Nome do ativo
        """
        self.retornos = np.asarray(retornos)
        self.datas = datas if datas is not None else np.arange(len(retornos))
        self.nome_ativo = nome_ativo
        
    def serie_retornos(self, titulo: str = None, 
                      salvar: bool = True) -> plt.Figure:
        """
        Plota série temporal de retornos.
        
        Returns:
            Figura
        """
        fig, ax = plt.subplots(figsize=TAMANHO_FIGURA)
        
        ax.plot(self.datas, self.retornos * 100, color=CORES['primaria'],
               linewidth=0.5, alpha=0.8)
        ax.axhline(y=0, color='black', linewidth=0.5)
        
        # Destacar extremos
        quantil_01 = np.percentile(self.retornos, 1) * 100
        quantil_99 = np.percentile(self.retornos, 99) * 100
        
        mascara_neg = self.retornos * 100 < quantil_01
        mascara_pos = self.retornos * 100 > quantil_99
        
        ax.scatter(np.array(self.datas)[mascara_neg], 
                  self.retornos[mascara_neg] * 100,
                  color=CORES['quaternaria'], s=20, zorder=5,
                  label=f'Extremos negativos (<1%)')
        ax.scatter(np.array(self.datas)[mascara_pos],
                  self.retornos[mascara_pos] * 100,
                  color=CORES['terciaria'], s=20, zorder=5,
                  label=f'Extremos positivos (>99%)')
        
        ax.set_xlabel('Data', fontsize=12)
        ax.set_ylabel('Retorno (%)', fontsize=12)
        ax.set_title(titulo or f'Retornos Diários - {self.nome_ativo}', fontsize=14)
        ax.legend(loc='upper right', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # Estatísticas no gráfico
        stats_text = (f'Média: {np.mean(self.retornos)*100:.3f}%\n'
                     f'Volatilidade: {np.std(self.retornos)*100:.3f}%\n'
                     f'Mínimo: {np.min(self.retornos)*100:.2f}%\n'
                     f'Máximo: {np.max(self.retornos)*100:.2f}%')
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
               fontsize=9, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        ax.text(0.99, 0.01, f'Autor: {AUTOR}', transform=ax.transAxes,
                fontsize=8, alpha=0.5, ha='right', va='bottom')
        
        plt.tight_layout()
        
        if salvar:
            fig.savefig(obter_caminho_grafico('serie_retornos.png'),
                       dpi=DPI_GRAFICOS, bbox_inches='tight')
        
        return fig
    
    def var_backtesting(self, vars_calculados: np.ndarray, 
                       retornos_oos: np.ndarray,
                       nivel_confianca: float,
                       datas: pd.DatetimeIndex = None,
                       titulo: str = None,
                       salvar: bool = True) -> plt.Figure:
        """
        Visualiza backtesting de VaR.
        
        Args:
            vars_calculados: VaR calculados
            retornos_oos: Retornos out-of-sample
            nivel_confianca: Nível de confiança
            datas: Datas correspondentes
            titulo: Título
            salvar: Salvar
            
        Returns:
            Figura
        """
        fig, ax = plt.subplots(figsize=TAMANHO_FIGURA_GRANDE)
        
        if datas is None:
            datas = np.arange(len(retornos_oos))
        
        # Retornos
        perdas = -retornos_oos * 100
        ax.plot(datas, perdas, color=CORES['primaria'], 
               linewidth=0.5, alpha=0.7, label='Perdas (%)')
        
        # VaR
        ax.plot(datas, vars_calculados * 100, color=CORES['quaternaria'],
               linewidth=1.5, label=f'VaR {nivel_confianca*100:.0f}%')
        
        # Violações
        violacoes = perdas > vars_calculados * 100
        ax.scatter(np.array(datas)[violacoes], perdas[violacoes],
                  color=CORES['quaternaria'], s=30, marker='x',
                  zorder=5, label=f'Violações ({np.sum(violacoes)})')
        
        ax.axhline(y=0, color='black', linewidth=0.5)
        
        ax.set_xlabel('Data', fontsize=12)
        ax.set_ylabel('Perda / VaR (%)', fontsize=12)
        ax.set_title(titulo or f'Backtesting de VaR - {self.nome_ativo}', fontsize=14)
        ax.legend(loc='upper right', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # Estatísticas
        taxa_violacao = np.sum(violacoes) / len(violacoes)
        taxa_esperada = 1 - nivel_confianca
        stats_text = (f'Violações: {np.sum(violacoes)}\n'
                     f'Taxa real: {taxa_violacao*100:.2f}%\n'
                     f'Taxa esperada: {taxa_esperada*100:.2f}%\n'
                     f'Razão: {taxa_violacao/taxa_esperada:.2f}')
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
               fontsize=9, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        ax.text(0.99, 0.01, f'Autor: {AUTOR}', transform=ax.transAxes,
                fontsize=8, alpha=0.5, ha='right', va='bottom')
        
        plt.tight_layout()
        
        if salvar:
            fig.savefig(obter_caminho_grafico('var_backtesting.png'),
                       dpi=DPI_GRAFICOS, bbox_inches='tight')
        
        return fig
    
    def comparacao_var_metodos(self, resultados: pd.DataFrame,
                               titulo: str = None,
                               salvar: bool = True) -> plt.Figure:
        """
        Compara VaR de diferentes métodos.
        
        Args:
            resultados: DataFrame com VaR por método
            titulo: Título
            salvar: Salvar
            
        Returns:
            Figura
        """
        fig, ax = plt.subplots(figsize=TAMANHO_FIGURA)
        
        metodos = resultados.drop('Nivel', axis=1).columns.tolist()
        niveis = resultados['Nivel'].tolist()
        
        x = np.arange(len(niveis))
        largura = 0.12
        cores = list(CORES.values())
        
        for i, metodo in enumerate(metodos):
            valores = resultados[metodo].values * 100
            ax.bar(x + i*largura, valores, largura, 
                  label=metodo, color=cores[i], alpha=0.8)
        
        ax.set_xlabel('Nível de Confiança', fontsize=12)
        ax.set_ylabel('VaR (%)', fontsize=12)
        ax.set_title(titulo or f'Comparação de Métodos de VaR - {self.nome_ativo}',
                    fontsize=14)
        ax.set_xticks(x + largura * (len(metodos)-1) / 2)
        ax.set_xticklabels(niveis)
        ax.legend(loc='upper left', fontsize=9)
        ax.grid(True, alpha=0.3, axis='y')
        
        ax.text(0.99, 0.01, f'Autor: {AUTOR}', transform=ax.transAxes,
                fontsize=8, alpha=0.5, ha='right', va='bottom')
        
        plt.tight_layout()
        
        if salvar:
            fig.savefig(obter_caminho_grafico('comparacao_var_metodos.png'),
                       dpi=DPI_GRAFICOS, bbox_inches='tight')
        
        return fig
    
    def var_rolante(self, vars_rolantes: dict, 
                   datas: pd.DatetimeIndex = None,
                   titulo: str = None,
                   salvar: bool = True) -> plt.Figure:
        """
        Plota VaR rolante de múltiplos métodos.
        
        Args:
            vars_rolantes: Dict método: array de VaR
            datas: Datas
            titulo: Título
            salvar: Salvar
            
        Returns:
            Figura
        """
        fig, ax = plt.subplots(figsize=TAMANHO_FIGURA_GRANDE)
        
        cores_lista = list(CORES.values())
        
        for i, (nome, var) in enumerate(vars_rolantes.items()):
            if datas is not None and len(datas) >= len(var):
                x = datas[-len(var):]
            else:
                x = np.arange(len(var))
            
            ax.plot(x, var * 100, color=cores_lista[i],
                   linewidth=1, label=nome, alpha=0.8)
        
        ax.set_xlabel('Data', fontsize=12)
        ax.set_ylabel('VaR (%)', fontsize=12)
        ax.set_title(titulo or f'VaR Rolante - {self.nome_ativo}', fontsize=14)
        ax.legend(loc='upper right', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        ax.text(0.99, 0.01, f'Autor: {AUTOR}', transform=ax.transAxes,
                fontsize=8, alpha=0.5, ha='right', va='bottom')
        
        plt.tight_layout()
        
        if salvar:
            fig.savefig(obter_caminho_grafico('var_rolante.png'),
                       dpi=DPI_GRAFICOS, bbox_inches='tight')
        
        return fig
    
    def volatilidade_retornos(self, janela: int = 21,
                              titulo: str = None,
                              salvar: bool = True) -> plt.Figure:
        """
        Plota volatilidade rolante e retornos.
        
        Args:
            janela: Janela para volatilidade
            titulo: Título
            salvar: Salvar
            
        Returns:
            Figura
        """
        fig, axes = plt.subplots(2, 1, figsize=TAMANHO_FIGURA, 
                                 sharex=True, gridspec_kw={'height_ratios': [2, 1]})
        
        # Volatilidade rolante
        vol_rolante = pd.Series(self.retornos).rolling(janela).std() * np.sqrt(252) * 100
        
        ax = axes[0]
        ax.plot(self.datas, self.retornos * 100, color=CORES['primaria'],
               linewidth=0.5, alpha=0.7, label='Retornos')
        ax.axhline(y=0, color='black', linewidth=0.5)
        ax.set_ylabel('Retorno (%)', fontsize=12)
        ax.set_title(titulo or f'Retornos e Volatilidade - {self.nome_ativo}',
                    fontsize=14)
        ax.legend(loc='upper right', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        ax = axes[1]
        ax.fill_between(self.datas, 0, vol_rolante, color=CORES['secundaria'],
                       alpha=0.7, label=f'Volatilidade ({janela} dias)')
        ax.set_xlabel('Data', fontsize=12)
        ax.set_ylabel('Volatilidade (%)', fontsize=12)
        ax.legend(loc='upper right', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        fig.text(0.99, 0.01, f'Autor: {AUTOR}', fontsize=8,
                alpha=0.5, ha='right', va='bottom')
        
        plt.tight_layout()
        
        if salvar:
            fig.savefig(obter_caminho_grafico('volatilidade_retornos.png'),
                       dpi=DPI_GRAFICOS, bbox_inches='tight')
        
        return fig
    
    def drawdown(self, titulo: str = None, salvar: bool = True) -> plt.Figure:
        """
        Plota drawdown da série.
        
        Returns:
            Figura
        """
        # Calcular riqueza relativa
        riqueza = np.exp(np.cumsum(self.retornos))
        maximo_acumulado = np.maximum.accumulate(riqueza)
        drawdown = (riqueza - maximo_acumulado) / maximo_acumulado * 100
        
        fig, axes = plt.subplots(2, 1, figsize=TAMANHO_FIGURA,
                                 sharex=True, gridspec_kw={'height_ratios': [2, 1]})
        
        # Riqueza
        ax = axes[0]
        ax.plot(self.datas, riqueza, color=CORES['primaria'], linewidth=1)
        ax.plot(self.datas, maximo_acumulado, color=CORES['quaternaria'],
               linewidth=0.5, linestyle='--', alpha=0.7)
        ax.set_ylabel('Riqueza Relativa', fontsize=12)
        ax.set_title(titulo or f'Drawdown - {self.nome_ativo}', fontsize=14)
        ax.grid(True, alpha=0.3)
        
        # Drawdown
        ax = axes[1]
        ax.fill_between(self.datas, 0, drawdown, color=CORES['quaternaria'], alpha=0.7)
        ax.set_xlabel('Data', fontsize=12)
        ax.set_ylabel('Drawdown (%)', fontsize=12)
        ax.grid(True, alpha=0.3)
        
        # Estatísticas
        max_dd = np.min(drawdown)
        stats_text = f'Máximo Drawdown: {max_dd:.2f}%'
        axes[1].text(0.02, 0.1, stats_text, transform=axes[1].transAxes,
                    fontsize=10, bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        fig.text(0.99, 0.01, f'Autor: {AUTOR}', fontsize=8,
                alpha=0.5, ha='right', va='bottom')
        
        plt.tight_layout()
        
        if salvar:
            fig.savefig(obter_caminho_grafico('drawdown.png'),
                       dpi=DPI_GRAFICOS, bbox_inches='tight')
        
        return fig


if __name__ == '__main__':
    # Teste do módulo
    np.random.seed(42)
    
    # Gerar dados sintéticos
    n = 2500
    retornos = np.random.standard_t(4, n) * 0.015
    datas = pd.date_range('2014-01-01', periods=n, freq='B')
    
    # Gerar gráficos
    graficos = GraficosRisco(retornos, datas, 'IBOVESPA Sintético')
    
    graficos.serie_retornos()
    graficos.volatilidade_retornos()
    graficos.drawdown()
    
    print("Gráficos de risco gerados!")
    plt.show()
