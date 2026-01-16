# Modelo de Distribuições de Cauda Extra-Pesada para Risco de Mercado
# Autor: Luiz Tiago Wilcke
# Módulo: Block Maxima

"""
Módulo para análise de Block Maxima.
Método clássico de Teoria de Valores Extremos usando distribuição GEV.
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


class AnaliseBlockMaxima:
    """
    Análise de Block Maxima usando distribuição GEV (Generalized Extreme Value).
    
    A distribuição GEV unifica:
    - Gumbel (ξ = 0): Caudas exponenciais
    - Fréchet (ξ > 0): Caudas pesadas
    - Weibull (ξ < 0): Caudas limitadas
    """
    
    def __init__(self, dados: np.ndarray, datas: pd.DatetimeIndex = None):
        """
        Inicializa a análise de Block Maxima.
        
        Args:
            dados: Array de dados
            datas: Índice de datas (opcional)
        """
        self.dados = np.asarray(dados)
        self.datas = datas
        self.n = len(self.dados)
        self.blocos = None
        self.maximos = None
        self.xi = None
        self.mu = None
        self.sigma = None
        self.ajustado = False
        
    def criar_blocos(self, tamanho_bloco: int = None, 
                     metodo: str = 'fixo') -> np.ndarray:
        """
        Divide os dados em blocos e extrai máximos.
        
        Args:
            tamanho_bloco: Tamanho de cada bloco (dias)
            metodo: 'fixo' ou 'anual' ou 'mensal'
            
        Returns:
            Array com máximos de cada bloco
        """
        if metodo == 'anual' and self.datas is not None:
            # Agrupar por ano
            df = pd.DataFrame({'dados': self.dados}, index=self.datas)
            self.maximos = df.groupby(df.index.year)['dados'].max().values
            self.blocos = df.index.year.unique()
            
        elif metodo == 'mensal' and self.datas is not None:
            # Agrupar por mês
            df = pd.DataFrame({'dados': self.dados}, index=self.datas)
            self.maximos = df.groupby(df.index.to_period('M'))['dados'].max().values
            self.blocos = df.index.to_period('M').unique()
            
        else:  # fixo
            if tamanho_bloco is None:
                tamanho_bloco = 21  # ~1 mês de trading
            
            n_blocos = self.n // tamanho_bloco
            
            self.maximos = np.array([
                np.max(self.dados[i*tamanho_bloco:(i+1)*tamanho_bloco])
                for i in range(n_blocos)
            ])
            self.blocos = np.arange(n_blocos)
        
        return self.maximos
    
    def ajustar_gev(self, maximos: np.ndarray = None) -> dict:
        """
        Ajusta distribuição GEV aos máximos de bloco.
        
        Args:
            maximos: Array de máximos (usa calculados se None)
            
        Returns:
            Dicionário com parâmetros estimados
        """
        if maximos is not None:
            self.maximos = maximos
        elif self.maximos is None:
            self.criar_blocos()
        
        n = len(self.maximos)
        
        if n < 10:
            raise ValueError(f"Poucos blocos ({n}). Reduza o tamanho do bloco.")
        
        # Estimação por máxima verossimilhança
        def log_verossimilhanca_neg(params):
            xi, mu, sigma = params
            
            if sigma <= 0:
                return 1e10
            
            y = (self.maximos - mu) / sigma
            
            if abs(xi) < 1e-10:
                # Caso Gumbel
                ll = -n * np.log(sigma) - np.sum(y) - np.sum(np.exp(-y))
            else:
                t = 1 + xi * y
                
                if np.any(t <= 0):
                    return 1e10
                
                ll = -n * np.log(sigma) - (1 + 1/xi) * np.sum(np.log(t)) - \
                     np.sum(np.power(t, -1/xi))
            
            return -ll
        
        # Estimativas iniciais (método dos momentos)
        media = np.mean(self.maximos)
        std = np.std(self.maximos)
        
        # Gumbel como ponto inicial
        sigma_init = std * np.sqrt(6) / np.pi
        mu_init = media - 0.5772 * sigma_init
        xi_init = 0.1
        
        # Otimização
        resultado = minimize(
            log_verossimilhanca_neg,
            x0=[xi_init, mu_init, sigma_init],
            method='Nelder-Mead',
            options={'maxiter': 2000}
        )
        
        self.xi, self.mu, self.sigma = resultado.x
        self.ajustado = True
        
        # Métricas
        log_ll = -resultado.fun
        aic = 6 - 2 * log_ll  # 3 parâmetros
        bic = 3 * np.log(n) - 2 * log_ll
        
        return {
            'xi': self.xi,
            'mu': self.mu,
            'sigma': self.sigma,
            'n_blocos': n,
            'log_verossimilhanca': log_ll,
            'aic': aic,
            'bic': bic,
            'tipo_distribuicao': self._identificar_tipo()
        }
    
    def _identificar_tipo(self) -> str:
        """Identifica o tipo de distribuição GEV."""
        if self.xi is None:
            return 'Não ajustado'
        
        if abs(self.xi) < 0.05:
            return 'Gumbel (cauda exponencial)'
        elif self.xi > 0:
            return 'Fréchet (cauda pesada)'
        else:
            return 'Weibull (cauda limitada)'
    
    def quantil_gev(self, probabilidade: float) -> float:
        """
        Calcula quantil da distribuição GEV.
        
        Args:
            probabilidade: Probabilidade
            
        Returns:
            Quantil
        """
        if not self.ajustado:
            raise ValueError("Ajuste o modelo primeiro")
        
        y_p = -np.log(probabilidade)
        
        if abs(self.xi) < 1e-10:
            # Gumbel
            quantil = self.mu - self.sigma * np.log(y_p)
        else:
            # Fréchet/Weibull
            quantil = self.mu + (self.sigma / self.xi) * (np.power(y_p, -self.xi) - 1)
        
        return quantil
    
    def nivel_retorno(self, periodo_retorno: float) -> float:
        """
        Calcula nível de retorno para período especificado em blocos.
        
        Args:
            periodo_retorno: Período em número de blocos
            
        Returns:
            Nível de retorno
        """
        probabilidade = 1 - 1/periodo_retorno
        return self.quantil_gev(probabilidade)
    
    def pdf_gev(self, x: np.ndarray) -> np.ndarray:
        """
        Função densidade de probabilidade da GEV.
        
        Args:
            x: Valores
            
        Returns:
            PDF
        """
        if not self.ajustado:
            raise ValueError("Ajuste o modelo primeiro")
        
        x = np.asarray(x)
        y = (x - self.mu) / self.sigma
        
        if abs(self.xi) < 1e-10:
            t = np.exp(-y)
            pdf = (1/self.sigma) * t * np.exp(-t)
        else:
            t = 1 + self.xi * y
            t = np.maximum(t, 1e-10)
            pdf = (1/self.sigma) * np.power(t, -(1 + 1/self.xi)) * \
                  np.exp(-np.power(t, -1/self.xi))
            pdf[t <= 0] = 0
        
        return pdf
    
    def cdf_gev(self, x: np.ndarray) -> np.ndarray:
        """
        Função de distribuição acumulada da GEV.
        
        Args:
            x: Valores
            
        Returns:
            CDF
        """
        if not self.ajustado:
            raise ValueError("Ajuste o modelo primeiro")
        
        x = np.asarray(x)
        y = (x - self.mu) / self.sigma
        
        if abs(self.xi) < 1e-10:
            cdf = np.exp(-np.exp(-y))
        else:
            t = 1 + self.xi * y
            t = np.maximum(t, 1e-10)
            cdf = np.exp(-np.power(t, -1/self.xi))
            cdf[t <= 0] = 0 if self.xi > 0 else 1
        
        return cdf
    
    def intervalo_confianca_parametros(self, nivel: float = 0.95) -> dict:
        """
        Calcula intervalo de confiança aproximado para os parâmetros.
        
        Args:
            nivel: Nível de confiança
            
        Returns:
            Dicionário com intervalos
        """
        if not self.ajustado:
            raise ValueError("Ajuste o modelo primeiro")
        
        n = len(self.maximos)
        z = stats.norm.ppf((1 + nivel) / 2)
        
        # Erro padrão aproximado (baseado em informação de Fisher assintótica)
        # Estes são valores aproximados
        se_xi = abs(self.xi) * np.sqrt(1.11 / n) if abs(self.xi) > 0.05 else 0.5/np.sqrt(n)
        se_mu = self.sigma * np.sqrt(1.17 / n)
        se_sigma = self.sigma * np.sqrt(0.61 / n)
        
        return {
            'xi': (self.xi - z*se_xi, self.xi + z*se_xi),
            'mu': (self.mu - z*se_mu, self.mu + z*se_mu),
            'sigma': (self.sigma - z*se_sigma, self.sigma + z*se_sigma),
            'nivel_confianca': nivel
        }
    
    def teste_bondade_ajuste(self) -> dict:
        """
        Realiza testes de bondade de ajuste.
        
        Returns:
            Resultados dos testes
        """
        if not self.ajustado:
            raise ValueError("Ajuste o modelo primeiro")
        
        # Transformação PIT
        u = self.cdf_gev(self.maximos)
        u = np.clip(u, 0.001, 0.999)
        
        # Teste KS
        ks_stat, ks_pvalue = stats.kstest(u, 'uniform')
        
        # Anderson-Darling
        u_sort = np.sort(u)
        n = len(u_sort)
        i = np.arange(1, n + 1)
        
        ad_stat = -n - (1/n) * np.sum(
            (2*i - 1) * (np.log(u_sort) + np.log(1 - u_sort[::-1]))
        )
        
        return {
            'kolmogorov_smirnov_stat': ks_stat,
            'kolmogorov_smirnov_pvalue': ks_pvalue,
            'anderson_darling_stat': ad_stat
        }
    
    def comparar_tamanhos_bloco(self, tamanhos: list = None) -> pd.DataFrame:
        """
        Compara estimativas para diferentes tamanhos de bloco.
        
        Args:
            tamanhos: Lista de tamanhos
            
        Returns:
            DataFrame com comparação
        """
        if tamanhos is None:
            tamanhos = [5, 10, 21, 42, 63, 126, 252]  # Dias de trading
        
        resultados = []
        
        for tam in tamanhos:
            if self.n // tam < 10:
                continue
            
            try:
                self.criar_blocos(tamanho_bloco=tam)
                params = self.ajustar_gev()
                
                resultados.append({
                    'tamanho_bloco': tam,
                    'n_blocos': len(self.maximos),
                    'xi': params['xi'],
                    'mu': params['mu'],
                    'sigma': params['sigma'],
                    'aic': params['aic'],
                    'tipo': params['tipo_distribuicao']
                })
            except Exception:
                continue
        
        return pd.DataFrame(resultados)
    
    def imprimir_resultados(self):
        """Imprime resultados da análise Block Maxima."""
        imprimir_separador("ANÁLISE BLOCK MAXIMA - GEV")
        print(f"Autor: {AUTOR}\n")
        
        if not self.ajustado:
            self.criar_blocos()
            self.ajustar_gev()
        
        print(f"Número Total de Observações: {self.n}")
        print(f"Número de Blocos: {len(self.maximos)}")
        print(f"Tipo de Distribuição: {self._identificar_tipo()}")
        
        print("\nPARÂMETROS GEV ESTIMADOS:")
        print(f"  ξ (xi) - forma:       {formatar_numero(self.xi)}")
        print(f"  μ (mu) - localização: {formatar_numero(self.mu)}")
        print(f"  σ (sigma) - escala:   {formatar_numero(self.sigma)}")
        
        print("\nINTERPRETAÇÃO DE ξ:")
        if self.xi > 0:
            print(f"  ξ > 0: Cauda pesada (Fréchet)")
            print(f"  Momentos finitos até ordem: {int(1/self.xi)}")
        elif abs(self.xi) < 0.05:
            print("  ξ ≈ 0: Cauda exponencial (Gumbel)")
        else:
            print(f"  ξ < 0: Cauda limitada (Weibull)")
            print(f"  Limite superior finito em: {formatar_numero(self.mu - self.sigma/self.xi)}")
        
        # Níveis de retorno
        print("\nNÍVEIS DE RETORNO (por bloco):")
        for periodo in [10, 25, 50, 100]:
            nivel = self.nivel_retorno(periodo)
            print(f"  {periodo:4d} blocos: {formatar_numero(nivel)}")
        
        # Intervalos de confiança
        ic = self.intervalo_confianca_parametros()
        print("\nINTERVALOS DE CONFIANÇA (95%):")
        print(f"  ξ ∈ [{formatar_numero(ic['xi'][0])}, {formatar_numero(ic['xi'][1])}]")
        print(f"  μ ∈ [{formatar_numero(ic['mu'][0])}, {formatar_numero(ic['mu'][1])}]")
        print(f"  σ ∈ [{formatar_numero(ic['sigma'][0])}, {formatar_numero(ic['sigma'][1])}]")
        
        # Teste de ajuste
        teste = self.teste_bondade_ajuste()
        print("\nTESTE DE BONDADE DE AJUSTE:")
        print(f"  Estatística KS: {formatar_numero(teste['kolmogorov_smirnov_stat'])}")
        print(f"  p-valor KS:     {formatar_numero(teste['kolmogorov_smirnov_pvalue'])}")


if __name__ == '__main__':
    # Teste do módulo
    np.random.seed(42)
    
    # Gerar dados de Fréchet (GEV com xi > 0)
    xi_verdadeiro = 0.2
    n = 5000
    
    # Simulação via GEV
    u = np.random.uniform(0, 1, n)
    dados = 0 + 1 * (np.power(-np.log(u), -xi_verdadeiro) - 1) / xi_verdadeiro
    
    # Análise Block Maxima
    bm = AnaliseBlockMaxima(dados)
    bm.criar_blocos(tamanho_bloco=50)
    bm.ajustar_gev()
    bm.imprimir_resultados()
    
    print(f"\n{'='*80}")
    print("COMPARAÇÃO COM VALOR VERDADEIRO")
    print('='*80)
    print(f"  ξ verdadeiro: {xi_verdadeiro:.5f}")
    print(f"  ξ estimado:   {bm.xi:.5f}")
