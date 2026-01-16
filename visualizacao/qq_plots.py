# Modelo de Distribuições de Cauda Extra-Pesada para Risco de Mercado
# Autor: Luiz Tiago Wilcke
# Módulo: QQ-Plots e Diagnósticos

"""
Módulo para geração de QQ-plots e diagnósticos de ajuste.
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
    AUTOR, obter_caminho_grafico
)

try:
    plt.style.use('seaborn-v0_8-whitegrid')
except:
    pass


class QQPlots:
    """
    Classe para geração de QQ-plots e diagnósticos.
    """
    
    def __init__(self, dados: np.ndarray, nome_dados: str = 'Dados'):
        """
        Inicializa o gerador de QQ-plots.
        
        Args:
            dados: Array de dados
            nome_dados: Nome descritivo
        """
        self.dados = np.asarray(dados)
        self.nome_dados = nome_dados
        
    def qq_normal(self, titulo: str = None, 
                  salvar: bool = True) -> plt.Figure:
        """
        QQ-plot contra distribuição normal.
        
        Returns:
            Figura
        """
        fig, ax = plt.subplots(figsize=TAMANHO_FIGURA)
        
        # QQ-plot
        res = stats.probplot(self.dados, dist='norm')
        theoretical = res[0][0]
        sample = res[0][1]
        
        ax.scatter(theoretical, sample, color=CORES['primaria'], 
                  alpha=0.6, s=20, edgecolor='white')
        
        # Linha de referência
        linha_x = np.array([theoretical.min(), theoretical.max()])
        slope, intercept, _, _, _ = stats.linregress(theoretical, sample)
        ax.plot(linha_x, slope * linha_x + intercept, 
               color=CORES['quaternaria'], linestyle='--', linewidth=2,
               label='Linha de Referência')
        
        # Linha 45 graus
        ax.plot(linha_x, linha_x * np.std(self.dados) + np.mean(self.dados),
               color='gray', linestyle=':', linewidth=1, 
               label='45° (Normal Perfeita)')
        
        ax.set_xlabel('Quantis Teóricos (Normal)', fontsize=12)
        ax.set_ylabel('Quantis Amostrais', fontsize=12)
        ax.set_title(titulo or f'QQ-Plot Normal - {self.nome_dados}', fontsize=14)
        ax.legend(loc='upper left', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # Teste de normalidade
        shapiro_stat, shapiro_pval = stats.shapiro(
            self.dados[:min(5000, len(self.dados))]
        )
        jb_stat, jb_pval = stats.jarque_bera(self.dados)
        
        stats_text = (f'Shapiro-Wilk p={shapiro_pval:.4f}\n'
                     f'Jarque-Bera p={jb_pval:.4f}')
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
               fontsize=9, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        ax.text(0.99, 0.01, f'Autor: {AUTOR}', transform=ax.transAxes,
                fontsize=8, alpha=0.5, ha='right', va='bottom')
        
        plt.tight_layout()
        
        if salvar:
            fig.savefig(obter_caminho_grafico('qq_normal.png'),
                       dpi=DPI_GRAFICOS, bbox_inches='tight')
        
        return fig
    
    def qq_t_student(self, gl: float = None, titulo: str = None,
                     salvar: bool = True) -> plt.Figure:
        """
        QQ-plot contra distribuição t-Student.
        
        Args:
            gl: Graus de liberdade (estimado se None)
            titulo: Título
            salvar: Salvar
            
        Returns:
            Figura
        """
        fig, ax = plt.subplots(figsize=TAMANHO_FIGURA)
        
        # Estimar parâmetros se não fornecidos
        if gl is None:
            params = stats.t.fit(self.dados)
            gl, loc, scale = params
        else:
            loc = np.mean(self.dados)
            scale = np.std(self.dados)
        
        # Padronizar dados
        dados_pad = (self.dados - loc) / scale
        
        # Quantis teóricos
        n = len(dados_pad)
        quantis_emp = np.sort(dados_pad)
        p = (np.arange(1, n + 1) - 0.5) / n
        quantis_teo = stats.t.ppf(p, gl)
        
        ax.scatter(quantis_teo, quantis_emp, color=CORES['terciaria'],
                  alpha=0.6, s=20, edgecolor='white')
        
        # Linhas de referência
        linha_x = np.array([quantis_teo.min(), quantis_teo.max()])
        ax.plot(linha_x, linha_x, color=CORES['quaternaria'],
               linestyle='--', linewidth=2, label='45° (Ajuste Perfeito)')
        
        ax.set_xlabel(f'Quantis Teóricos (t-Student, ν={gl:.2f})', fontsize=12)
        ax.set_ylabel('Quantis Amostrais', fontsize=12)
        ax.set_title(titulo or f'QQ-Plot t-Student - {self.nome_dados}', fontsize=14)
        ax.legend(loc='upper left', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # Estatísticas
        ks_stat, ks_pval = stats.kstest(dados_pad, 't', args=(gl,))
        stats_text = (f'Graus de liberdade: {gl:.3f}\n'
                     f'KS p-valor: {ks_pval:.4f}')
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
               fontsize=9, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        ax.text(0.99, 0.01, f'Autor: {AUTOR}', transform=ax.transAxes,
                fontsize=8, alpha=0.5, ha='right', va='bottom')
        
        plt.tight_layout()
        
        if salvar:
            fig.savefig(obter_caminho_grafico('qq_t_student.png'),
                       dpi=DPI_GRAFICOS, bbox_inches='tight')
        
        return fig
    
    def qq_gpd(self, xi: float, sigma: float, threshold: float,
               dados_excesso: np.ndarray = None,
               titulo: str = None, salvar: bool = True) -> plt.Figure:
        """
        QQ-plot contra GPD para os excessos.
        
        Args:
            xi: Parâmetro de forma
            sigma: Parâmetro de escala
            threshold: Threshold
            dados_excesso: Excessos (calculados se None)
            titulo: Título
            salvar: Salvar
            
        Returns:
            Figura
        """
        fig, ax = plt.subplots(figsize=TAMANHO_FIGURA)
        
        if dados_excesso is None:
            dados_excesso = self.dados[self.dados > threshold] - threshold
        
        n = len(dados_excesso)
        excessos_ord = np.sort(dados_excesso)
        p = (np.arange(1, n + 1) - 0.5) / n
        
        # Quantis teóricos GPD
        if abs(xi) < 1e-10:
            quantis_teo = -sigma * np.log(1 - p)
        else:
            quantis_teo = (sigma / xi) * (np.power(1 - p, -xi) - 1)
        
        ax.scatter(quantis_teo, excessos_ord, color=CORES['secundaria'],
                  alpha=0.6, s=20, edgecolor='white')
        
        # Linha de referência
        linha_x = np.array([0, quantis_teo.max()])
        ax.plot(linha_x, linha_x, color=CORES['quaternaria'],
               linestyle='--', linewidth=2, label='45° (Ajuste Perfeito)')
        
        ax.set_xlabel(f'Quantis Teóricos (GPD, ξ={xi:.3f})', fontsize=12)
        ax.set_ylabel('Quantis Amostrais (Excessos)', fontsize=12)
        ax.set_title(titulo or f'QQ-Plot GPD - {self.nome_dados}', fontsize=14)
        ax.legend(loc='upper left', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        stats_text = (f'ξ = {xi:.4f}\n'
                     f'σ = {sigma:.4f}\n'
                     f'Threshold = {threshold:.4f}\n'
                     f'N° excessos = {n}')
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
               fontsize=9, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        ax.text(0.99, 0.01, f'Autor: {AUTOR}', transform=ax.transAxes,
                fontsize=8, alpha=0.5, ha='right', va='bottom')
        
        plt.tight_layout()
        
        if salvar:
            fig.savefig(obter_caminho_grafico('qq_gpd.png'),
                       dpi=DPI_GRAFICOS, bbox_inches='tight')
        
        return fig
    
    def comparar_qq_multiple(self, titulo: str = None,
                             salvar: bool = True) -> plt.Figure:
        """
        Compara QQ-plots de múltiplas distribuições.
        
        Returns:
            Figura
        """
        fig, axes = plt.subplots(2, 2, figsize=TAMANHO_FIGURA_GRANDE)
        
        # 1. Normal
        ax = axes[0, 0]
        res = stats.probplot(self.dados, dist='norm')
        ax.scatter(res[0][0], res[0][1], color=CORES['primaria'],
                  alpha=0.6, s=15, edgecolor='white')
        ax.plot(res[0][0], res[0][0] * np.std(self.dados) + np.mean(self.dados),
               color=CORES['quaternaria'], linestyle='--', linewidth=1.5)
        ax.set_xlabel('Quantis Teóricos', fontsize=10)
        ax.set_ylabel('Quantis Amostrais', fontsize=10)
        ax.set_title('Normal', fontsize=12)
        ax.grid(True, alpha=0.3)
        
        # 2. t-Student
        ax = axes[0, 1]
        params = stats.t.fit(self.dados)
        gl = params[0]
        dados_pad = (self.dados - params[1]) / params[2]
        n = len(dados_pad)
        quantis_emp = np.sort(dados_pad)
        p = (np.arange(1, n + 1) - 0.5) / n
        quantis_teo = stats.t.ppf(p, gl)
        ax.scatter(quantis_teo, quantis_emp, color=CORES['terciaria'],
                  alpha=0.6, s=15, edgecolor='white')
        ax.plot([quantis_teo.min(), quantis_teo.max()],
               [quantis_teo.min(), quantis_teo.max()],
               color=CORES['quaternaria'], linestyle='--', linewidth=1.5)
        ax.set_xlabel('Quantis Teóricos', fontsize=10)
        ax.set_ylabel('Quantis Amostrais', fontsize=10)
        ax.set_title(f't-Student (ν={gl:.2f})', fontsize=12)
        ax.grid(True, alpha=0.3)
        
        # 3. Exponencial (cauda positiva)
        ax = axes[1, 0]
        dados_pos = self.dados[self.dados > 0]
        if len(dados_pos) > 100:
            loc, scale = stats.expon.fit(dados_pos)
            dados_pad = (dados_pos - loc) / scale
            quantis_emp = np.sort(dados_pad)
            n = len(dados_pad)
            p = (np.arange(1, n + 1) - 0.5) / n
            quantis_teo = stats.expon.ppf(p)
            ax.scatter(quantis_teo, quantis_emp, color=CORES['secundaria'],
                      alpha=0.6, s=15, edgecolor='white')
            ax.plot([0, quantis_teo.max()], [0, quantis_teo.max()],
                   color=CORES['quaternaria'], linestyle='--', linewidth=1.5)
        ax.set_xlabel('Quantis Teóricos', fontsize=10)
        ax.set_ylabel('Quantis Amostrais', fontsize=10)
        ax.set_title('Exponencial (cauda positiva)', fontsize=12)
        ax.grid(True, alpha=0.3)
        
        # 4. Laplace
        ax = axes[1, 1]
        loc, scale = stats.laplace.fit(self.dados)
        dados_pad = (self.dados - loc) / scale
        quantis_emp = np.sort(dados_pad)
        n = len(dados_pad)
        p = (np.arange(1, n + 1) - 0.5) / n
        quantis_teo = stats.laplace.ppf(p)
        ax.scatter(quantis_teo, quantis_emp, color=CORES['quintenaria'],
                  alpha=0.6, s=15, edgecolor='white')
        ax.plot([quantis_teo.min(), quantis_teo.max()],
               [quantis_teo.min(), quantis_teo.max()],
               color=CORES['quaternaria'], linestyle='--', linewidth=1.5)
        ax.set_xlabel('Quantis Teóricos', fontsize=10)
        ax.set_ylabel('Quantis Amostrais', fontsize=10)
        ax.set_title('Laplace', fontsize=12)
        ax.grid(True, alpha=0.3)
        
        fig.suptitle(titulo or f'Comparação de QQ-Plots - {self.nome_dados}',
                    fontsize=16, y=1.02)
        
        fig.text(0.99, 0.01, f'Autor: {AUTOR}', fontsize=8,
                alpha=0.5, ha='right', va='bottom')
        
        plt.tight_layout()
        
        if salvar:
            fig.savefig(obter_caminho_grafico('qq_comparacao.png'),
                       dpi=DPI_GRAFICOS, bbox_inches='tight')
        
        return fig
    
    def diagnostico_caudas(self, titulo: str = None,
                           salvar: bool = True) -> plt.Figure:
        """
        Diagnóstico específico para caudas.
        
        Returns:
            Figura
        """
        fig, axes = plt.subplots(1, 2, figsize=TAMANHO_FIGURA_GRANDE)
        
        n = len(self.dados)
        
        # Cauda direita
        ax = axes[0]
        dados_pos = self.dados[self.dados > np.percentile(self.dados, 90)]
        if len(dados_pos) > 30:
            quantis_emp = np.sort(dados_pos)
            m = len(quantis_emp)
            p = (np.arange(1, m + 1) - 0.5) / m
            
            # Normal
            mu, sigma = np.mean(dados_pos), np.std(dados_pos)
            quantis_norm = stats.norm.ppf(p, mu, sigma)
            ax.scatter(quantis_norm, quantis_emp, color=CORES['primaria'],
                      alpha=0.5, s=20, label='vs Normal')
            
            # t-Student
            params_t = stats.t.fit(dados_pos)
            quantis_t = stats.t.ppf(p, *params_t)
            ax.scatter(quantis_t, quantis_emp, color=CORES['terciaria'],
                      alpha=0.5, s=20, marker='s', label='vs t-Student')
            
            # Linha de referência
            rng = [quantis_emp.min(), quantis_emp.max()]
            ax.plot(rng, rng, color='black', linestyle='--', linewidth=1)
            
        ax.set_xlabel('Quantis Teóricos', fontsize=12)
        ax.set_ylabel('Quantis Amostrais', fontsize=12)
        ax.set_title('Cauda Superior (>90º percentil)', fontsize=14)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # Cauda esquerda
        ax = axes[1]
        dados_neg = self.dados[self.dados < np.percentile(self.dados, 10)]
        if len(dados_neg) > 30:
            quantis_emp = np.sort(dados_neg)
            m = len(quantis_emp)
            p = (np.arange(1, m + 1) - 0.5) / m
            
            # Normal
            mu, sigma = np.mean(dados_neg), np.std(dados_neg)
            quantis_norm = stats.norm.ppf(p, mu, sigma)
            ax.scatter(quantis_norm, quantis_emp, color=CORES['primaria'],
                      alpha=0.5, s=20, label='vs Normal')
            
            # t-Student
            params_t = stats.t.fit(dados_neg)
            quantis_t = stats.t.ppf(p, *params_t)
            ax.scatter(quantis_t, quantis_emp, color=CORES['terciaria'],
                      alpha=0.5, s=20, marker='s', label='vs t-Student')
            
            # Linha de referência
            rng = [quantis_emp.min(), quantis_emp.max()]
            ax.plot(rng, rng, color='black', linestyle='--', linewidth=1)
            
        ax.set_xlabel('Quantis Teóricos', fontsize=12)
        ax.set_ylabel('Quantis Amostrais', fontsize=12)
        ax.set_title('Cauda Inferior (<10º percentil)', fontsize=14)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        fig.suptitle(titulo or f'Diagnóstico de Caudas - {self.nome_dados}',
                    fontsize=16, y=1.02)
        
        fig.text(0.99, 0.01, f'Autor: {AUTOR}', fontsize=8,
                alpha=0.5, ha='right', va='bottom')
        
        plt.tight_layout()
        
        if salvar:
            fig.savefig(obter_caminho_grafico('diagnostico_caudas.png'),
                       dpi=DPI_GRAFICOS, bbox_inches='tight')
        
        return fig


if __name__ == '__main__':
    # Teste do módulo
    np.random.seed(42)
    
    # Gerar dados com cauda pesada
    dados = np.random.standard_t(4, 2500) * 0.015
    
    # Gerar gráficos
    qq = QQPlots(dados, 'Retornos Sintéticos')
    
    qq.qq_normal()
    qq.qq_t_student()
    qq.comparar_qq_multiple()
    qq.diagnostico_caudas()
    
    print("QQ-plots gerados!")
    plt.show()
