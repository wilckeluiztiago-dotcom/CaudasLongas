# Modelo de Distribuições de Cauda Extra-Pesada para Risco de Mercado
# Autor: Luiz Tiago Wilcke
# Módulo: Peaks Over Threshold (POT)

"""
Módulo para análise de Peaks Over Threshold.
Metodologia fundamental em Teoria de Valores Extremos para modelar caudas.
"""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configuracao.configuracao import (
    PRECISAO_DECIMAL, formatar_numero, imprimir_separador, AUTOR,
    PERCENTIL_THRESHOLD_INICIAL
)


class AnalisePOT:
    """
    Análise de Peaks Over Threshold para modelagem de extremos.
    
    A metodologia POT:
    1. Seleciona um threshold u
    2. Modela os excessos X - u | X > u com GPD
    3. Usa GPD para inferir quantis extremos
    """
    
    def __init__(self, dados: np.ndarray):
        """
        Inicializa a análise POT.
        
        Args:
            dados: Array de dados (retornos ou perdas)
        """
        self.dados = np.asarray(dados)
        self.n = len(self.dados)
        self.threshold = None
        self.excessos = None
        self.n_excessos = None
        self.xi = None
        self.sigma = None
        self.ajustado = False
        
    def mean_residual_life(self, thresholds: np.ndarray = None) -> pd.DataFrame:
        """
        Calcula a função Mean Residual Life para seleção de threshold.
        
        Para GPD, o MRL deve ser aproximadamente linear.
        
        Args:
            thresholds: Array de thresholds para testar
            
        Returns:
            DataFrame com threshold, MRL e erro padrão
        """
        if thresholds is None:
            thresholds = np.percentile(self.dados, np.linspace(70, 99, 50))
        
        resultados = []
        
        for u in thresholds:
            excessos = self.dados[self.dados > u] - u
            n_exc = len(excessos)
            
            if n_exc > 10:
                mrl = np.mean(excessos)
                se = np.std(excessos) / np.sqrt(n_exc)
                
                resultados.append({
                    'threshold': u,
                    'n_excessos': n_exc,
                    'mrl': mrl,
                    'erro_padrao': se,
                    'ic_inferior': mrl - 1.96 * se,
                    'ic_superior': mrl + 1.96 * se
                })
        
        return pd.DataFrame(resultados)
    
    def selecionar_threshold(self, metodo: str = 'quantil', 
                             percentil: float = None) -> float:
        """
        Seleciona threshold ótimo para análise POT.
        
        Args:
            metodo: Método de seleção ('quantil', 'mrl', 'automatico')
            percentil: Percentil para método quantil
            
        Returns:
            Threshold selecionado
        """
        if metodo == 'quantil':
            if percentil is None:
                percentil = PERCENTIL_THRESHOLD_INICIAL
            self.threshold = np.percentile(self.dados, percentil * 100)
            
        elif metodo == 'mrl':
            # Buscar região linear no MRL plot
            mrl_dados = self.mean_residual_life()
            
            # Usar derivada segunda para encontrar região linear
            mrl_vals = mrl_dados['mrl'].values
            derivada2 = np.diff(np.diff(mrl_vals))
            
            # Encontrar ponto onde derivada segunda é mínima
            idx_linear = np.argmin(np.abs(derivada2)) + 1
            self.threshold = mrl_dados['threshold'].iloc[idx_linear]
            
        else:  # automatico
            # Regra do polegar: usar raiz quadrada de n observações extremas
            k = int(np.sqrt(self.n))
            dados_ordenados = np.sort(self.dados)[::-1]
            self.threshold = dados_ordenados[min(k, self.n - 1)]
        
        # Calcular excessos
        self.excessos = self.dados[self.dados > self.threshold] - self.threshold
        self.n_excessos = len(self.excessos)
        
        return self.threshold
    
    def ajustar_gpd(self, threshold: float = None) -> dict:
        """
        Ajusta GPD aos excessos sobre o threshold.
        
        Args:
            threshold: Threshold (usa o selecionado se None)
            
        Returns:
            Dicionário com parâmetros estimados
        """
        if threshold is not None:
            self.threshold = threshold
            self.excessos = self.dados[self.dados > threshold] - threshold
            self.n_excessos = len(self.excessos)
        elif self.threshold is None:
            self.selecionar_threshold()
        
        if self.n_excessos < 10:
            raise ValueError(f"Poucos excessos ({self.n_excessos}). Reduza o threshold.")
        
        # Estimar parâmetros por máxima verossimilhança
        def log_verossimilhanca_neg(params):
            xi, sigma = params
            
            if sigma <= 0:
                return 1e10
            
            y = self.excessos / sigma
            
            if abs(xi) < 1e-10:
                # Caso exponencial
                ll = -self.n_excessos * np.log(sigma) - np.sum(y)
            else:
                base = 1 + xi * y
                if np.any(base <= 0):
                    return 1e10
                ll = -self.n_excessos * np.log(sigma) - (1 + 1/xi) * np.sum(np.log(base))
            
            return -ll
        
        # Estimativas iniciais - método dos momentos
        media = np.mean(self.excessos)
        variancia = np.var(self.excessos)
        
        xi_init = 0.5 * (media**2 / variancia - 1)
        sigma_init = 0.5 * media * (media**2 / variancia + 1)
        
        xi_init = np.clip(xi_init, -0.5, 2.0)
        sigma_init = max(sigma_init, 0.001)
        
        # Otimização
        resultado = minimize(
            log_verossimilhanca_neg,
            x0=[xi_init, sigma_init],
            method='Nelder-Mead',
            options={'maxiter': 1000}
        )
        
        self.xi, self.sigma = resultado.x
        self.ajustado = True
        
        # Métricas de ajuste
        log_ll = -resultado.fun
        aic = 4 - 2 * log_ll  # 2 parâmetros
        bic = 2 * np.log(self.n_excessos) - 2 * log_ll
        
        return {
            'xi': self.xi,
            'sigma': self.sigma,
            'threshold': self.threshold,
            'n_excessos': self.n_excessos,
            'taxa_excesso': self.n_excessos / self.n,
            'log_verossimilhanca': log_ll,
            'aic': aic,
            'bic': bic
        }
    
    def calcular_quantil(self, probabilidade: float) -> float:
        """
        Calcula quantil extremo usando o modelo POT.
        
        Args:
            probabilidade: Probabilidade (ex: 0.999)
            
        Returns:
            Quantil correspondente
        """
        if not self.ajustado:
            raise ValueError("Ajuste o modelo primeiro")
        
        p = 1 - probabilidade
        taxa_excesso = self.n_excessos / self.n
        
        # Fórmula do quantil POT
        if abs(self.xi) < 1e-10:
            quantil = self.threshold - self.sigma * np.log(p / taxa_excesso)
        else:
            quantil = self.threshold + (self.sigma / self.xi) * \
                      ((p / taxa_excesso)**(-self.xi) - 1)
        
        return quantil
    
    def calcular_var(self, nivel_confianca: float) -> float:
        """
        Calcula VaR usando modelo POT.
        
        Args:
            nivel_confianca: Nível de confiança
            
        Returns:
            VaR
        """
        return self.calcular_quantil(nivel_confianca)
    
    def calcular_es(self, nivel_confianca: float) -> float:
        """
        Calcula Expected Shortfall usando modelo POT.
        
        Args:
            nivel_confianca: Nível de confiança
            
        Returns:
            ES
        """
        if not self.ajustado:
            raise ValueError("Ajuste o modelo primeiro")
        
        var = self.calcular_var(nivel_confianca)
        
        if self.xi < 1:
            es = var / (1 - self.xi) + \
                 (self.sigma - self.xi * self.threshold) / (1 - self.xi)
        else:
            es = np.inf
        
        return es
    
    def nivel_retorno(self, periodo_retorno: float) -> float:
        """
        Calcula o nível de retorno para um período específico.
        
        Args:
            periodo_retorno: Período de retorno em número de observações
            
        Returns:
            Nível de retorno
        """
        if not self.ajustado:
            raise ValueError("Ajuste o modelo primeiro")
        
        prob = 1 - 1/periodo_retorno
        return self.calcular_quantil(prob)
    
    def teste_bondade_ajuste(self) -> dict:
        """
        Realiza testes de bondade de ajuste da GPD.
        
        Returns:
            Dicionário com resultados dos testes
        """
        if not self.ajustado:
            raise ValueError("Ajuste o modelo primeiro")
        
        # Transformação PIT
        if abs(self.xi) < 1e-10:
            u = 1 - np.exp(-self.excessos / self.sigma)
        else:
            u = 1 - np.power(1 + self.xi * self.excessos / self.sigma, -1/self.xi)
        
        u = np.clip(u, 0.001, 0.999)
        
        # Teste KS
        ks_stat, ks_pvalue = stats.kstest(u, 'uniform')
        
        # Teste de Anderson-Darling modificado
        u_sort = np.sort(u)
        n = len(u_sort)
        i = np.arange(1, n + 1)
        
        ad_stat = -n - (1/n) * np.sum(
            (2*i - 1) * (np.log(u_sort) + np.log(1 - u_sort[::-1]))
        )
        
        return {
            'kolmogorov_smirnov_stat': ks_stat,
            'kolmogorov_smirnov_pvalue': ks_pvalue,
            'anderson_darling_stat': ad_stat,
        }
    
    def analisar_estabilidade_threshold(self, 
                                        thresholds: np.ndarray = None) -> pd.DataFrame:
        """
        Analisa estabilidade das estimativas para diferentes thresholds.
        
        Args:
            thresholds: Array de thresholds para testar
            
        Returns:
            DataFrame com estimativas por threshold
        """
        if thresholds is None:
            percentis = np.linspace(80, 98, 30)
            thresholds = np.percentile(self.dados, percentis)
        
        resultados = []
        
        for u in thresholds:
            try:
                excessos = self.dados[self.dados > u] - u
                n_exc = len(excessos)
                
                if n_exc < 20:
                    continue
                
                # Ajuste rápido
                media = np.mean(excessos)
                variancia = np.var(excessos)
                
                xi_mom = 0.5 * (media**2 / variancia - 1)
                sigma_mom = 0.5 * media * (media**2 / variancia + 1)
                
                # Sigma modificado (invariante ao threshold se modelo correto)
                sigma_star = sigma_mom - xi_mom * u
                
                resultados.append({
                    'threshold': u,
                    'n_excessos': n_exc,
                    'xi': xi_mom,
                    'sigma': sigma_mom,
                    'sigma_star': sigma_star
                })
                
            except Exception:
                continue
        
        return pd.DataFrame(resultados)
    
    def imprimir_resultados(self):
        """Imprime resultados da análise POT."""
        imprimir_separador("ANÁLISE PEAKS OVER THRESHOLD (POT)")
        print(f"Autor: {AUTOR}\n")
        
        if not self.ajustado:
            self.selecionar_threshold()
            self.ajustar_gpd()
        
        print(f"Número Total de Observações: {self.n}")
        print(f"Threshold Selecionado: {formatar_numero(self.threshold)}")
        print(f"Número de Excessos: {self.n_excessos}")
        print(f"Taxa de Excesso: {formatar_numero(self.n_excessos/self.n)}")
        
        print("\nPARÂMETROS GPD ESTIMADOS:")
        print(f"  ξ (xi) - forma:      {formatar_numero(self.xi)}")
        print(f"  σ (sigma) - escala:  {formatar_numero(self.sigma)}")
        
        print("\nINTERPRETAÇÃO DO ÍNDICE DE CAUDA:")
        if self.xi > 0:
            print(f"  ξ > 0: Cauda pesada (tipo Fréchet/Pareto)")
            print(f"  Momentos finitos até ordem: {int(1/self.xi)}")
        elif self.xi == 0:
            print("  ξ = 0: Cauda exponencial")
        else:
            print(f"  ξ < 0: Cauda limitada (tipo Weibull)")
        
        # Quantis extremos
        print("\nQUANTIS EXTREMOS (VaR):")
        for nivel in [0.95, 0.99, 0.995, 0.999]:
            var = self.calcular_var(nivel)
            print(f"  q{nivel*100:.1f}%: {formatar_numero(var)}")
        
        # Níveis de retorno
        print("\nNÍVEIS DE RETORNO:")
        for periodo in [10, 50, 100, 250, 500]:
            nivel = self.nivel_retorno(periodo)
            print(f"  {periodo:4d} dias: {formatar_numero(nivel)}")
        
        # Teste de ajuste
        teste = self.teste_bondade_ajuste()
        print("\nTESTE DE BONDADE DE AJUSTE:")
        print(f"  Estatística KS: {formatar_numero(teste['kolmogorov_smirnov_stat'])}")
        print(f"  p-valor KS:     {formatar_numero(teste['kolmogorov_smirnov_pvalue'])}")


if __name__ == '__main__':
    # Teste do módulo
    np.random.seed(42)
    
    # Gerar dados de Pareto (cauda pesada)
    xi_verdadeiro = 0.3
    dados = (np.random.pareto(1/xi_verdadeiro, 5000) + 1)
    
    # Análise POT
    pot = AnalisePOT(dados)
    pot.imprimir_resultados()
    
    print(f"\n{'='*80}")
    print("COMPARAÇÃO COM VALOR VERDADEIRO")
    print('='*80)
    print(f"  ξ verdadeiro: {xi_verdadeiro:.5f}")
    print(f"  ξ estimado:   {pot.xi:.5f}")
