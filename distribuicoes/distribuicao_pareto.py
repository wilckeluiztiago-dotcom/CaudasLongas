# Modelo de Distribuições de Cauda Extra-Pesada para Risco de Mercado
# Autor: Luiz Tiago Wilcke
# Módulo: Distribuição de Pareto Generalizada

"""
Módulo para implementação da Distribuição de Pareto Generalizada (GPD).
Fundamental para modelagem de caudas pesadas em Teoria de Valores Extremos.
"""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize, brentq
from scipy.special import gamma
import warnings
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configuracao.configuracao import (
    PRECISAO_DECIMAL, formatar_numero, imprimir_separador, AUTOR
)

warnings.filterwarnings('ignore')


class DistribuicaoParetoGeneralizada:
    """
    Implementação da Distribuição de Pareto Generalizada (GPD).
    
    A GPD é definida por:
    G(x) = 1 - (1 + ξx/σ)^(-1/ξ) para ξ ≠ 0
    G(x) = 1 - exp(-x/σ) para ξ = 0
    
    Parâmetros:
        xi (ξ): Parâmetro de forma (índice de cauda)
        sigma (σ): Parâmetro de escala
        mu (μ): Parâmetro de localização (threshold)
    """
    
    def __init__(self, xi: float = None, sigma: float = None, mu: float = 0):
        """
        Inicializa a distribuição GPD.
        
        Args:
            xi: Parâmetro de forma
            sigma: Parâmetro de escala
            mu: Parâmetro de localização (threshold)
        """
        self.xi = xi
        self.sigma = sigma
        self.mu = mu
        self.ajustado = False
        self.dados_excesso = None
        self.log_verossimilhanca = None
        self.aic = None
        self.bic = None
        
    def pdf(self, x: np.ndarray) -> np.ndarray:
        """
        Função densidade de probabilidade.
        
        Args:
            x: Valores para calcular a PDF
            
        Returns:
            Valores da PDF
        """
        x = np.asarray(x)
        y = (x - self.mu) / self.sigma
        
        if np.abs(self.xi) < 1e-10:
            # Caso ξ = 0 (exponencial)
            pdf_vals = np.exp(-y) / self.sigma
        else:
            # Caso geral
            base = 1 + self.xi * y
            base = np.maximum(base, 0)  # Evitar valores negativos
            pdf_vals = (1/self.sigma) * np.power(base, -(1 + 1/self.xi))
            pdf_vals[base <= 0] = 0
        
        pdf_vals[x < self.mu] = 0
        return pdf_vals
    
    def cdf(self, x: np.ndarray) -> np.ndarray:
        """
        Função de distribuição acumulada.
        
        Args:
            x: Valores para calcular a CDF
            
        Returns:
            Valores da CDF
        """
        x = np.asarray(x)
        y = (x - self.mu) / self.sigma
        
        if np.abs(self.xi) < 1e-10:
            cdf_vals = 1 - np.exp(-y)
        else:
            base = 1 + self.xi * y
            base = np.maximum(base, 0)
            cdf_vals = 1 - np.power(base, -1/self.xi)
            cdf_vals[base <= 0] = 1 if self.xi > 0 else 0
        
        cdf_vals[x < self.mu] = 0
        return cdf_vals
    
    def quantil(self, p: np.ndarray) -> np.ndarray:
        """
        Função quantil (inversa da CDF).
        
        Args:
            p: Probabilidades (entre 0 e 1)
            
        Returns:
            Quantis correspondentes
        """
        p = np.asarray(p)
        
        if np.abs(self.xi) < 1e-10:
            quantis = self.mu - self.sigma * np.log(1 - p)
        else:
            quantis = self.mu + (self.sigma / self.xi) * (np.power(1 - p, -self.xi) - 1)
        
        return quantis
    
    def gerar_amostras(self, n: int) -> np.ndarray:
        """
        Gera amostras aleatórias da distribuição.
        
        Args:
            n: Número de amostras
            
        Returns:
            Array de amostras
        """
        u = np.random.uniform(0, 1, n)
        return self.quantil(u)
    
    def _log_verossimilhanca_negativa(self, params: tuple, dados: np.ndarray) -> float:
        """
        Calcula a log-verossimilhança negativa para otimização.
        
        Args:
            params: Tupla (xi, sigma)
            dados: Dados de excesso
            
        Returns:
            Log-verossimilhança negativa
        """
        xi, sigma = params
        
        if sigma <= 0:
            return 1e10
        
        n = len(dados)
        y = dados / sigma
        
        if np.abs(xi) < 1e-10:
            # Caso exponencial
            ll = -n * np.log(sigma) - np.sum(y)
        else:
            base = 1 + xi * y
            
            if np.any(base <= 0):
                return 1e10
            
            ll = -n * np.log(sigma) - (1 + 1/xi) * np.sum(np.log(base))
        
        return -ll
    
    def ajustar(self, dados: np.ndarray, threshold: float = None) -> dict:
        """
        Ajusta a distribuição GPD aos dados.
        
        Args:
            dados: Dados para ajuste
            threshold: Limiar para excessos
            
        Returns:
            Dicionário com parâmetros estimados
        """
        dados = np.asarray(dados)
        
        if threshold is not None:
            self.mu = threshold
            self.dados_excesso = dados[dados > threshold] - threshold
        else:
            self.mu = 0
            self.dados_excesso = dados
        
        if len(self.dados_excesso) < 10:
            raise ValueError("Dados insuficientes para ajuste da GPD")
        
        # Estimativas iniciais pelo método dos momentos
        media = np.mean(self.dados_excesso)
        variancia = np.var(self.dados_excesso)
        
        xi_init = 0.5 * (media**2 / variancia - 1)
        sigma_init = 0.5 * media * (media**2 / variancia + 1)
        
        # Limitar valores iniciais
        xi_init = np.clip(xi_init, -0.5, 2.0)
        sigma_init = max(sigma_init, 0.001)
        
        # Otimização por máxima verossimilhança
        resultado = minimize(
            self._log_verossimilhanca_negativa,
            x0=[xi_init, sigma_init],
            args=(self.dados_excesso,),
            method='Nelder-Mead',
            options={'maxiter': 1000}
        )
        
        self.xi, self.sigma = resultado.x
        self.ajustado = True
        
        # Calcular métricas de ajuste
        n = len(self.dados_excesso)
        self.log_verossimilhanca = -resultado.fun
        self.aic = 2 * 2 - 2 * self.log_verossimilhanca
        self.bic = np.log(n) * 2 - 2 * self.log_verossimilhanca
        
        return {
            'xi': self.xi,
            'sigma': self.sigma,
            'mu': self.mu,
            'log_verossimilhanca': self.log_verossimilhanca,
            'aic': self.aic,
            'bic': self.bic,
            'n_excessos': n
        }
    
    def calcular_var(self, nivel_confianca: float, n_total: int, n_excesso: int) -> float:
        """
        Calcula o Value at Risk usando GPD.
        
        Args:
            nivel_confianca: Nível de confiança (ex: 0.99)
            n_total: Número total de observações
            n_excesso: Número de observações acima do threshold
            
        Returns:
            VaR no nível de confiança especificado
        """
        if not self.ajustado:
            raise ValueError("Ajuste a distribuição primeiro")
        
        # Probabilidade de exceder o threshold
        prob_excesso = n_excesso / n_total
        
        # Quantil da GPD
        p = (1 - nivel_confianca) / prob_excesso
        
        if p >= 1:
            return self.mu
        
        var = self.mu + (self.sigma / self.xi) * (np.power(p, -self.xi) - 1)
        
        return var
    
    def calcular_es(self, nivel_confianca: float, n_total: int, n_excesso: int) -> float:
        """
        Calcula o Expected Shortfall usando GPD.
        
        Args:
            nivel_confianca: Nível de confiança
            n_total: Número total de observações
            n_excesso: Número de observações acima do threshold
            
        Returns:
            Expected Shortfall
        """
        if not self.ajustado:
            raise ValueError("Ajuste a distribuição primeiro")
        
        var = self.calcular_var(nivel_confianca, n_total, n_excesso)
        
        if self.xi < 1:
            es = var / (1 - self.xi) + (self.sigma - self.xi * self.mu) / (1 - self.xi)
        else:
            es = np.inf
        
        return es
    
    def teste_bondade_ajuste(self, dados: np.ndarray = None) -> dict:
        """
        Realiza testes de bondade de ajuste.
        
        Args:
            dados: Dados para teste (usa dados de ajuste se None)
            
        Returns:
            Dicionário com resultados dos testes
        """
        if dados is None:
            dados = self.dados_excesso
        
        if dados is None or not self.ajustado:
            raise ValueError("Ajuste a distribuição primeiro")
        
        # Transformação para uniforme via CDF
        u = self.cdf(dados + self.mu)
        
        # Teste Kolmogorov-Smirnov
        ks_stat, ks_pvalue = stats.kstest(u, 'uniform')
        
        # Teste Anderson-Darling
        ad_stat, ad_critical, ad_significance = stats.anderson(u, dist='norm')
        
        return {
            'kolmogorov_smirnov_stat': ks_stat,
            'kolmogorov_smirnov_pvalue': ks_pvalue,
            'anderson_darling_stat': ad_stat,
        }
    
    def imprimir_resultados(self):
        """Imprime os resultados do ajuste."""
        if not self.ajustado:
            print("Distribuição não ajustada.")
            return
        
        imprimir_separador("DISTRIBUIÇÃO DE PARETO GENERALIZADA (GPD)")
        print(f"Autor: {AUTOR}\n")
        
        print("PARÂMETROS ESTIMADOS:")
        print(f"  ξ (xi) - forma:        {formatar_numero(self.xi)}")
        print(f"  σ (sigma) - escala:    {formatar_numero(self.sigma)}")
        print(f"  μ (mu) - localização:  {formatar_numero(self.mu)}")
        
        print("\nINTERPRETAÇÃO DO ÍNDICE DE CAUDA (ξ):")
        if self.xi > 0:
            print(f"  ξ > 0: Cauda pesada (tipo Pareto/Fréchet)")
            print(f"  Momentos finitos até ordem {int(1/self.xi) if self.xi > 0 else 'infinita'}")
        elif self.xi == 0:
            print("  ξ = 0: Cauda exponencial (leve)")
        else:
            print(f"  ξ < 0: Cauda limitada (tipo Weibull)")
        
        print("\nMÉTRICAS DE AJUSTE:")
        print(f"  Log-verossimilhança:   {formatar_numero(self.log_verossimilhanca)}")
        print(f"  AIC:                   {formatar_numero(self.aic)}")
        print(f"  BIC:                   {formatar_numero(self.bic)}")
        print(f"  N° de excessos:        {len(self.dados_excesso)}")


if __name__ == '__main__':
    # Teste do módulo
    np.random.seed(42)
    
    # Gerar dados com cauda pesada (Pareto)
    xi_verdadeiro = 0.3
    sigma_verdadeiro = 1.0
    
    # Gerar usando método da inversão
    u = np.random.uniform(0, 1, 5000)
    dados = (np.power(1 - u, -xi_verdadeiro) - 1) * sigma_verdadeiro / xi_verdadeiro
    
    # Ajustar GPD
    gpd = DistribuicaoParetoGeneralizada()
    threshold = np.percentile(dados, 90)
    resultado = gpd.ajustar(dados, threshold=threshold)
    
    gpd.imprimir_resultados()
    
    print("\nCOMPARAÇÃO COM VALORES VERDADEIROS:")
    print(f"  ξ verdadeiro: {xi_verdadeiro:.5f}, estimado: {gpd.xi:.5f}")
    print(f"  σ verdadeiro: {sigma_verdadeiro:.5f}, estimado: {gpd.sigma:.5f}")
    
    # Calcular VaR e ES
    n_total = len(dados)
    n_excesso = len(gpd.dados_excesso)
    
    print("\nMÉTRICAS DE RISCO:")
    for nivel in [0.95, 0.99, 0.995]:
        var = gpd.calcular_var(nivel, n_total, n_excesso)
        es = gpd.calcular_es(nivel, n_total, n_excesso)
        print(f"  VaR {nivel*100:.1f}%: {formatar_numero(var)}, ES: {formatar_numero(es)}")
