# Modelo de Distribuições de Cauda Extra-Pesada para Risco de Mercado
# Autor: Luiz Tiago Wilcke
# Módulo: Gráficos de Distribuição

"""
Módulo para visualização de distribuições e ajustes.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configuracao.configuracao import (
    CORES, TAMANHO_FIGURA, TAMANHO_FIGURA_GRANDE, DPI_GRAFICOS,
    ESTILO_GRAFICO, AUTOR, obter_caminho_grafico, formatar_numero
)

# Configurar estilo
try:
    plt.style.use(ESTILO_GRAFICO)
except:
    plt.style.use('seaborn-v0_8-whitegrid')


class GraficosDistribuicao:
    """
    Classe para geração de gráficos de distribuições.
    """
    
    def __init__(self, dados: np.ndarray, nome_dados: str = 'Dados'):
        """
        Inicializa o gerador de gráficos.
        
        Args:
            dados: Array de dados
            nome_dados: Nome descritivo dos dados
        """
        self.dados = np.asarray(dados)
        self.nome_dados = nome_dados
        
    def histograma_com_ajuste(self, distribuicoes: dict = None, 
                              titulo: str = None,
                              salvar: bool = True,
                              nome_arquivo: str = None) -> plt.Figure:
        """
        Plota histograma com curvas de ajuste de distribuições.
        
        Args:
            distribuicoes: Dict com nome: objeto de distribuição
            titulo: Título do gráfico
            salvar: Se deve salvar
            nome_arquivo: Nome do arquivo
            
        Returns:
            Figura matplotlib
        """
        fig, ax = plt.subplots(figsize=TAMANHO_FIGURA)
        
        # Histograma
        n_bins = min(int(np.sqrt(len(self.dados))), 100)
        ax.hist(self.dados, bins=n_bins, density=True, alpha=0.7,
                color=CORES['primaria'], edgecolor='white', label='Dados')
        
        # Curvas de ajuste
        x = np.linspace(self.dados.min(), self.dados.max(), 500)
        
        if distribuicoes is None:
            # Ajustar automaticamente
            # Normal
            mu, sigma = stats.norm.fit(self.dados)
            ax.plot(x, stats.norm.pdf(x, mu, sigma), 
                   color=CORES['secundaria'], linewidth=2, label='Normal')
            
            # t-Student
            params_t = stats.t.fit(self.dados)
            ax.plot(x, stats.t.pdf(x, *params_t),
                   color=CORES['terciaria'], linewidth=2, label='t-Student')
        else:
            cores = list(CORES.values())
            for i, (nome, dist) in enumerate(distribuicoes.items()):
                if hasattr(dist, 'pdf'):
                    ax.plot(x, dist.pdf(x), color=cores[i+1], 
                           linewidth=2, label=nome)
        
        ax.set_xlabel('Valor', fontsize=12)
        ax.set_ylabel('Densidade', fontsize=12)
        ax.set_title(titulo or f'Distribuição de {self.nome_dados}', fontsize=14)
        ax.legend(loc='upper right', fontsize=10)
        
        # Marca d'água
        ax.text(0.99, 0.01, f'Autor: {AUTOR}', transform=ax.transAxes,
                fontsize=8, alpha=0.5, ha='right', va='bottom')
        
        plt.tight_layout()
        
        if salvar:
            nome = nome_arquivo or 'histograma_distribuicao.png'
            fig.savefig(obter_caminho_grafico(nome), dpi=DPI_GRAFICOS, 
                       bbox_inches='tight')
        
        return fig
    
    def comparar_caudas(self, titulo: str = None,
                        salvar: bool = True) -> plt.Figure:
        """
        Compara caudas empíricas com distribuições teóricas (log-log).
        
        Args:
            titulo: Título do gráfico
            salvar: Se deve salvar
            
        Returns:
            Figura
        """
        fig, axes = plt.subplots(1, 2, figsize=TAMANHO_FIGURA_GRANDE)
        
        # Cauda direita
        ax = axes[0]
        dados_pos = self.dados[self.dados > 0]
        dados_ord = np.sort(dados_pos)[::-1]
        n = len(dados_ord)
        prob_emp = np.arange(1, n + 1) / n
        
        ax.loglog(dados_ord, prob_emp, 'o', alpha=0.5, 
                 markersize=3, color=CORES['primaria'], label='Empírico')
        
        # Ajustar linha de Pareto
        threshold_idx = int(0.1 * n)
        log_x = np.log(dados_ord[:threshold_idx])
        log_p = np.log(prob_emp[:threshold_idx])
        slope, intercept = np.polyfit(log_x, log_p, 1)
        
        x_fit = dados_ord[:threshold_idx]
        y_fit = np.exp(intercept) * np.power(x_fit, slope)
        ax.loglog(x_fit, y_fit, '--', color=CORES['quaternaria'], 
                 linewidth=2, label=f'Pareto (α={-slope:.2f})')
        
        ax.set_xlabel('Valor', fontsize=12)
        ax.set_ylabel('P(X > x)', fontsize=12)
        ax.set_title('Cauda Direita', fontsize=14)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # Cauda esquerda
        ax = axes[1]
        dados_neg = -self.dados[self.dados < 0]
        if len(dados_neg) > 100:
            dados_ord = np.sort(dados_neg)[::-1]
            n = len(dados_ord)
            prob_emp = np.arange(1, n + 1) / n
            
            ax.loglog(dados_ord, prob_emp, 'o', alpha=0.5,
                     markersize=3, color=CORES['terciaria'], label='Empírico')
            
            # Ajustar linha
            threshold_idx = int(0.1 * n)
            if threshold_idx > 10:
                log_x = np.log(dados_ord[:threshold_idx])
                log_p = np.log(prob_emp[:threshold_idx])
                slope, intercept = np.polyfit(log_x, log_p, 1)
                
                x_fit = dados_ord[:threshold_idx]
                y_fit = np.exp(intercept) * np.power(x_fit, slope)
                ax.loglog(x_fit, y_fit, '--', color=CORES['quaternaria'],
                         linewidth=2, label=f'Pareto (α={-slope:.2f})')
        
        ax.set_xlabel('|Valor|', fontsize=12)
        ax.set_ylabel('P(X < -x)', fontsize=12)
        ax.set_title('Cauda Esquerda', fontsize=14)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        fig.suptitle(titulo or f'Análise de Caudas - {self.nome_dados}', 
                    fontsize=16, y=1.02)
        
        fig.text(0.99, 0.01, f'Autor: {AUTOR}', fontsize=8, 
                alpha=0.5, ha='right', va='bottom')
        
        plt.tight_layout()
        
        if salvar:
            fig.savefig(obter_caminho_grafico('analise_caudas.png'), 
                       dpi=DPI_GRAFICOS, bbox_inches='tight')
        
        return fig
    
    def hill_plot(self, k_min: int = 10, k_max: int = None,
                  titulo: str = None, salvar: bool = True) -> plt.Figure:
        """
        Gera o Hill plot para seleção de k e estimação de α.
        
        Args:
            k_min: k mínimo
            k_max: k máximo
            titulo: Título
            salvar: Salvar
            
        Returns:
            Figura
        """
        dados_abs = np.abs(self.dados)
        dados_ord = np.sort(dados_abs)[::-1]
        n = len(dados_ord)
        
        if k_max is None:
            k_max = min(500, n - 1)
        
        ks = np.arange(k_min, k_max + 1)
        gammas = []
        
        for k in ks:
            log_razoes = np.log(dados_ord[:k]) - np.log(dados_ord[k])
            gamma = np.mean(log_razoes)
            gammas.append(gamma)
        
        gammas = np.array(gammas)
        alphas = 1 / gammas
        
        fig, axes = plt.subplots(2, 1, figsize=TAMANHO_FIGURA)
        
        # γ vs k
        ax = axes[0]
        ax.plot(ks, gammas, color=CORES['primaria'], linewidth=1)
        ax.axhline(y=np.median(gammas), color=CORES['quaternaria'], 
                  linestyle='--', label=f'Mediana γ={np.median(gammas):.3f}')
        ax.set_xlabel('k', fontsize=12)
        ax.set_ylabel('γ = 1/α', fontsize=12)
        ax.set_title('Estimador de Hill (γ)', fontsize=14)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # α vs k
        ax = axes[1]
        ax.plot(ks, alphas, color=CORES['terciaria'], linewidth=1)
        ax.axhline(y=np.median(alphas), color=CORES['quaternaria'],
                  linestyle='--', label=f'Mediana α={np.median(alphas):.3f}')
        ax.set_xlabel('k', fontsize=12)
        ax.set_ylabel('α', fontsize=12)
        ax.set_title('Índice de Cauda (α)', fontsize=14)
        ax.set_ylim(0, min(10, np.percentile(alphas, 95)))
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        fig.suptitle(titulo or f'Hill Plot - {self.nome_dados}', 
                    fontsize=16, y=1.02)
        
        fig.text(0.99, 0.01, f'Autor: {AUTOR}', fontsize=8,
                alpha=0.5, ha='right', va='bottom')
        
        plt.tight_layout()
        
        if salvar:
            fig.savefig(obter_caminho_grafico('hill_plot.png'),
                       dpi=DPI_GRAFICOS, bbox_inches='tight')
        
        return fig
    
    def mean_residual_life_plot(self, titulo: str = None,
                                salvar: bool = True) -> plt.Figure:
        """
        Gera o Mean Residual Life plot para seleção de threshold.
        
        Returns:
            Figura
        """
        dados_pos = np.abs(self.dados)
        thresholds = np.percentile(dados_pos, np.linspace(70, 99, 50))
        
        mrls = []
        ses = []
        ns = []
        
        for u in thresholds:
            excessos = dados_pos[dados_pos > u] - u
            n = len(excessos)
            if n > 10:
                mrls.append(np.mean(excessos))
                ses.append(np.std(excessos) / np.sqrt(n))
                ns.append(n)
            else:
                mrls.append(np.nan)
                ses.append(np.nan)
                ns.append(n)
        
        mrls = np.array(mrls)
        ses = np.array(ses)
        
        fig, ax = plt.subplots(figsize=TAMANHO_FIGURA)
        
        mask = ~np.isnan(mrls)
        ax.plot(thresholds[mask], mrls[mask], 'o-', 
               color=CORES['primaria'], linewidth=1, markersize=4)
        ax.fill_between(thresholds[mask], 
                       mrls[mask] - 1.96*ses[mask],
                       mrls[mask] + 1.96*ses[mask],
                       alpha=0.3, color=CORES['primaria'])
        
        ax.set_xlabel('Threshold (u)', fontsize=12)
        ax.set_ylabel('Mean Residual Life', fontsize=12)
        ax.set_title(titulo or f'Mean Residual Life Plot - {self.nome_dados}',
                    fontsize=14)
        ax.grid(True, alpha=0.3)
        
        ax.text(0.99, 0.01, f'Autor: {AUTOR}', transform=ax.transAxes,
                fontsize=8, alpha=0.5, ha='right', va='bottom')
        
        plt.tight_layout()
        
        if salvar:
            fig.savefig(obter_caminho_grafico('mrl_plot.png'),
                       dpi=DPI_GRAFICOS, bbox_inches='tight')
        
        return fig
    
    def pdf_cdf_comparacao(self, distribuicoes: dict,
                           titulo: str = None,
                           salvar: bool = True) -> plt.Figure:
        """
        Compara PDF e CDF de múltiplas distribuições.
        
        Args:
            distribuicoes: Dict nome: distribuição
            titulo: Título
            salvar: Salvar
            
        Returns:
            Figura
        """
        fig, axes = plt.subplots(1, 2, figsize=TAMANHO_FIGURA_GRANDE)
        
        x = np.linspace(self.dados.min(), self.dados.max(), 500)
        cores = list(CORES.values())
        
        # PDF
        ax = axes[0]
        n_bins = min(int(np.sqrt(len(self.dados))), 100)
        ax.hist(self.dados, bins=n_bins, density=True, alpha=0.5,
               color='gray', edgecolor='white', label='Empírico')
        
        for i, (nome, dist) in enumerate(distribuicoes.items()):
            if hasattr(dist, 'pdf'):
                ax.plot(x, dist.pdf(x), color=cores[i], 
                       linewidth=2, label=nome)
        
        ax.set_xlabel('Valor', fontsize=12)
        ax.set_ylabel('Densidade', fontsize=12)
        ax.set_title('Função Densidade de Probabilidade', fontsize=14)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # CDF
        ax = axes[1]
        
        # Empírica
        dados_ord = np.sort(self.dados)
        cdf_emp = np.arange(1, len(dados_ord) + 1) / len(dados_ord)
        ax.step(dados_ord, cdf_emp, color='gray', alpha=0.7, 
               linewidth=1, label='Empírico')
        
        for i, (nome, dist) in enumerate(distribuicoes.items()):
            if hasattr(dist, 'cdf'):
                ax.plot(x, dist.cdf(x), color=cores[i],
                       linewidth=2, label=nome)
        
        ax.set_xlabel('Valor', fontsize=12)
        ax.set_ylabel('Probabilidade Acumulada', fontsize=12)
        ax.set_title('Função de Distribuição Acumulada', fontsize=14)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        fig.suptitle(titulo or f'Comparação de Distribuições - {self.nome_dados}',
                    fontsize=16, y=1.02)
        
        fig.text(0.99, 0.01, f'Autor: {AUTOR}', fontsize=8,
                alpha=0.5, ha='right', va='bottom')
        
        plt.tight_layout()
        
        if salvar:
            fig.savefig(obter_caminho_grafico('pdf_cdf_comparacao.png'),
                       dpi=DPI_GRAFICOS, bbox_inches='tight')
        
        return fig


if __name__ == '__main__':
    # Teste do módulo
    np.random.seed(42)
    
    # Gerar dados com cauda pesada
    dados = np.concatenate([
        np.random.standard_t(4, 4000) * 0.015,
        np.random.pareto(2, 1000) * 0.02 - 0.01
    ])
    
    # Gerar gráficos
    graficos = GraficosDistribuicao(dados, 'Retornos Sintéticos')
    
    graficos.histograma_com_ajuste()
    graficos.comparar_caudas()
    graficos.hill_plot()
    graficos.mean_residual_life_plot()
    
    print("Gráficos de distribuição gerados!")
    plt.show()
