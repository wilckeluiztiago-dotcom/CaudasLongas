# Modelo de Distribuições de Cauda Extra-Pesada para Risco de Mercado
# Autor: Luiz Tiago Wilcke
# Módulo: Distribuição de Fréchet

"""
Módulo para implementação da Distribuição de Fréchet (Valor Extremo Tipo II).
Usada para modelar máximos de distribuições com caudas pesadas.
"""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from scipy.special import gamma as gamma_func
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configuracao.configuracao import (
    PRECISAO_DECIMAL, formatar_numero, imprimir_separador, AUTOR
)


class DistribuicaoFrechet:
    """
    Implementação da Distribuição de Fréchet (Valores Extremos Tipo II).
    
    A distribuição de Fréchet é definida por:
    F(x) = exp(-(((x - μ)/σ))^(-α)) para x > μ
    
    Parâmetros:
        alpha (α): Parâmetro de forma (índice de cauda)
        sigma (σ): Parâmetro de escala
        mu (μ): Parâmetro de localização
    """
    
    def __init__(self, alpha: float = None, sigma: float = None, mu: float = 0):
        """
        Inicializa a distribuição de Fréchet.
        
        Args:
            alpha: Parâmetro de forma (> 0)
            sigma: Parâmetro de escala (> 0)
            mu: Parâmetro de localização
        """
        self.alpha = alpha
        self.sigma = sigma
        self.mu = mu
        self.ajustado = False
        self.dados_ajuste = None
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
        z = (x - self.mu) / self.sigma
        
        pdf_vals = np.zeros_like(x, dtype=float)
        mascara = z > 0
        
        pdf_vals[mascara] = (self.alpha / self.sigma) * \
                           np.power(z[mascara], -(self.alpha + 1)) * \
                           np.exp(-np.power(z[mascara], -self.alpha))
        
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
        z = (x - self.mu) / self.sigma
        
        cdf_vals = np.zeros_like(x, dtype=float)
        mascara = z > 0
        
        cdf_vals[mascara] = np.exp(-np.power(z[mascara], -self.alpha))
        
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
        quantis = self.mu + self.sigma * np.power(-np.log(p), -1/self.alpha)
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
    
    def media(self) -> float:
        """Calcula a média da distribuição (existe se α > 1)."""
        if self.alpha <= 1:
            return np.inf
        return self.mu + self.sigma * gamma_func(1 - 1/self.alpha)
    
    def variancia(self) -> float:
        """Calcula a variância da distribuição (existe se α > 2)."""
        if self.alpha <= 2:
            return np.inf
        g1 = gamma_func(1 - 1/self.alpha)
        g2 = gamma_func(1 - 2/self.alpha)
        return self.sigma**2 * (g2 - g1**2)
    
    def _log_verossimilhanca_negativa(self, params: tuple, dados: np.ndarray) -> float:
        """
        Calcula a log-verossimilhança negativa para otimização.
        
        Args:
            params: Tupla (alpha, sigma, mu)
            dados: Dados para ajuste
            
        Returns:
            Log-verossimilhança negativa
        """
        alpha, sigma, mu = params
        
        if alpha <= 0 or sigma <= 0:
            return 1e10
        
        z = (dados - mu) / sigma
        
        if np.any(z <= 0):
            return 1e10
        
        n = len(dados)
        
        ll = n * np.log(alpha) - n * np.log(sigma) - \
             (alpha + 1) * np.sum(np.log(z)) - np.sum(np.power(z, -alpha))
        
        return -ll
    
    def ajustar(self, dados: np.ndarray) -> dict:
        """
        Ajusta a distribuição de Fréchet aos dados.
        
        Args:
            dados: Dados para ajuste
            
        Returns:
            Dicionário com parâmetros estimados
        """
        dados = np.asarray(dados)
        dados = dados[dados > 0]  # Fréchet requer dados positivos
        
        if len(dados) < 10:
            raise ValueError("Dados insuficientes para ajuste")
        
        self.dados_ajuste = dados
        
        # Estimativas iniciais
        mu_init = np.min(dados) * 0.99
        dados_shift = dados - mu_init
        
        # Método dos momentos para estimativas iniciais
        media_log = np.mean(np.log(dados_shift))
        var_log = np.var(np.log(dados_shift))
        
        alpha_init = np.pi / (np.sqrt(6) * np.sqrt(var_log))
        sigma_init = np.exp(media_log) * alpha_init / gamma_func(1 - 1/max(alpha_init, 1.1))
        
        alpha_init = max(min(alpha_init, 10), 0.5)
        sigma_init = max(sigma_init, 0.001)
        
        # Otimização
        resultado = minimize(
            self._log_verossimilhanca_negativa,
            x0=[alpha_init, sigma_init, mu_init],
            args=(dados,),
            method='Nelder-Mead',
            options={'maxiter': 2000}
        )
        
        self.alpha, self.sigma, self.mu = resultado.x
        self.ajustado = True
        
        # Métricas de ajuste
        n = len(dados)
        self.log_verossimilhanca = -resultado.fun
        self.aic = 2 * 3 - 2 * self.log_verossimilhanca
        self.bic = np.log(n) * 3 - 2 * self.log_verossimilhanca
        
        return {
            'alpha': self.alpha,
            'sigma': self.sigma,
            'mu': self.mu,
            'log_verossimilhanca': self.log_verossimilhanca,
            'aic': self.aic,
            'bic': self.bic,
            'n_observacoes': n
        }
    
    def calcular_var(self, nivel_confianca: float) -> float:
        """
        Calcula o Value at Risk.
        
        Args:
            nivel_confianca: Nível de confiança (ex: 0.99)
            
        Returns:
            VaR no nível especificado
        """
        if not self.ajustado:
            raise ValueError("Ajuste a distribuição primeiro")
        
        return self.quantil(nivel_confianca)
    
    def calcular_es(self, nivel_confianca: float, n_simulacoes: int = 10000) -> float:
        """
        Calcula o Expected Shortfall via simulação.
        
        Args:
            nivel_confianca: Nível de confiança
            n_simulacoes: Número de simulações
            
        Returns:
            Expected Shortfall
        """
        if not self.ajustado:
            raise ValueError("Ajuste a distribuição primeiro")
        
        var = self.calcular_var(nivel_confianca)
        
        # Gerar amostras
        amostras = self.gerar_amostras(n_simulacoes)
        perdas_extremas = amostras[amostras > var]
        
        if len(perdas_extremas) > 0:
            return np.mean(perdas_extremas)
        else:
            return var
    
    def teste_bondade_ajuste(self) -> dict:
        """
        Realiza testes de bondade de ajuste.
        
        Returns:
            Dicionário com resultados dos testes
        """
        if not self.ajustado or self.dados_ajuste is None:
            raise ValueError("Ajuste a distribuição primeiro")
        
        # Transformação PIT
        u = self.cdf(self.dados_ajuste)
        
        # KS test
        ks_stat, ks_pvalue = stats.kstest(u, 'uniform')
        
        return {
            'kolmogorov_smirnov_stat': ks_stat,
            'kolmogorov_smirnov_pvalue': ks_pvalue,
        }
    
    def imprimir_resultados(self):
        """Imprime os resultados do ajuste."""
        if not self.ajustado:
            print("Distribuição não ajustada.")
            return
        
        imprimir_separador("DISTRIBUIÇÃO DE FRÉCHET (VALOR EXTREMO TIPO II)")
        print(f"Autor: {AUTOR}\n")
        
        print("PARÂMETROS ESTIMADOS:")
        print(f"  α (alpha) - forma:     {formatar_numero(self.alpha)}")
        print(f"  σ (sigma) - escala:    {formatar_numero(self.sigma)}")
        print(f"  μ (mu) - localização:  {formatar_numero(self.mu)}")
        
        print("\nCARACTERÍSTICAS DA DISTRIBUIÇÃO:")
        print(f"  Indice de cauda:       1/α = {formatar_numero(1/self.alpha)}")
        
        if self.alpha > 1:
            print(f"  Média:                 {formatar_numero(self.media())}")
        else:
            print("  Média:                 Infinita (α ≤ 1)")
        
        if self.alpha > 2:
            print(f"  Variância:             {formatar_numero(self.variancia())}")
        else:
            print("  Variância:             Infinita (α ≤ 2)")
        
        print("\nMÉTRICAS DE AJUSTE:")
        print(f"  Log-verossimilhança:   {formatar_numero(self.log_verossimilhanca)}")
        print(f"  AIC:                   {formatar_numero(self.aic)}")
        print(f"  BIC:                   {formatar_numero(self.bic)}")


if __name__ == '__main__':
    # Teste do módulo
    np.random.seed(42)
    
    # Gerar dados de Fréchet
    alpha_verdadeiro = 2.5
    sigma_verdadeiro = 1.0
    mu_verdadeiro = 0.0
    
    u = np.random.uniform(0.001, 0.999, 3000)
    dados = mu_verdadeiro + sigma_verdadeiro * np.power(-np.log(u), -1/alpha_verdadeiro)
    
    # Ajustar
    frechet = DistribuicaoFrechet()
    resultado = frechet.ajustar(dados)
    
    frechet.imprimir_resultados()
    
    print("\nCOMPARAÇÃO COM VALORES VERDADEIROS:")
    print(f"  α verdadeiro: {alpha_verdadeiro:.5f}, estimado: {frechet.alpha:.5f}")
    print(f"  σ verdadeiro: {sigma_verdadeiro:.5f}, estimado: {frechet.sigma:.5f}")
    print(f"  μ verdadeiro: {mu_verdadeiro:.5f}, estimado: {frechet.mu:.5f}")
    
    print("\nMÉTRICAS DE RISCO:")
    for nivel in [0.95, 0.99, 0.995]:
        var = frechet.calcular_var(nivel)
        es = frechet.calcular_es(nivel)
        print(f"  VaR {nivel*100:.1f}%: {formatar_numero(var)}, ES: {formatar_numero(es)}")
