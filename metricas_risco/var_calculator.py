# Modelo de Distribuições de Cauda Extra-Pesada para Risco de Mercado
# Autor: Luiz Tiago Wilcke
# Módulo: Cálculo de Value at Risk (VaR)

"""
Módulo para cálculo de Value at Risk usando diferentes metodologias:
- VaR Histórico
- VaR Paramétrico (Normal)
- VaR com Distribuição de Cauda Pesada (GPD, Fréchet)
- VaR EWMA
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
    NIVEIS_CONFIANCA, JANELA_ESTIMACAO
)


class CalculadorVaR:
    """
    Classe para cálculo de Value at Risk utilizando múltiplas metodologias.
    
    Atributos:
        retornos (np.ndarray): Série de retornos para análise
        janela (int): Janela de estimação
    """
    
    def __init__(self, retornos: np.ndarray, janela: int = JANELA_ESTIMACAO):
        """
        Inicializa o calculador de VaR.
        
        Args:
            retornos: Array de retornos
            janela: Janela de estimação em dias
        """
        self.retornos = np.asarray(retornos)
        self.janela = janela
        self.resultados = {}
        
    def var_historico(self, nivel_confianca: float) -> float:
        """
        Calcula VaR usando simulação histórica.
        
        Args:
            nivel_confianca: Nível de confiança (ex: 0.99)
            
        Returns:
            VaR histórico
        """
        quantil = 1 - nivel_confianca
        var = -np.percentile(self.retornos, quantil * 100)
        return var
    
    def var_parametrico_normal(self, nivel_confianca: float) -> float:
        """
        Calcula VaR assumindo distribuição normal.
        
        Args:
            nivel_confianca: Nível de confiança
            
        Returns:
            VaR paramétrico normal
        """
        media = np.mean(self.retornos)
        desvio = np.std(self.retornos)
        z_score = stats.norm.ppf(nivel_confianca)
        
        var = -(media - z_score * desvio)
        return var
    
    def var_parametrico_t_student(self, nivel_confianca: float) -> float:
        """
        Calcula VaR assumindo distribuição t-Student.
        
        Args:
            nivel_confianca: Nível de confiança
            
        Returns:
            VaR t-Student
        """
        # Estimar parâmetros da t-Student
        params = stats.t.fit(self.retornos)
        gl, loc, escala = params
        
        # Quantil da t-Student
        quantil = stats.t.ppf(1 - nivel_confianca, gl, loc, escala)
        
        var = -quantil
        return var
    
    def var_ewma(self, nivel_confianca: float, lambda_ewma: float = 0.94) -> float:
        """
        Calcula VaR usando volatilidade EWMA.
        
        Args:
            nivel_confianca: Nível de confiança
            lambda_ewma: Parâmetro de decaimento (padrão RiskMetrics: 0.94)
            
        Returns:
            VaR EWMA
        """
        n = len(self.retornos)
        variancia = np.zeros(n)
        variancia[0] = self.retornos[0]**2
        
        for t in range(1, n):
            variancia[t] = lambda_ewma * variancia[t-1] + \
                          (1 - lambda_ewma) * self.retornos[t-1]**2
        
        volatilidade_atual = np.sqrt(variancia[-1])
        z_score = stats.norm.ppf(nivel_confianca)
        
        var = z_score * volatilidade_atual
        return var
    
    def var_cornish_fisher(self, nivel_confianca: float) -> float:
        """
        Calcula VaR usando expansão de Cornish-Fisher.
        Ajusta para assimetria e curtose.
        
        Args:
            nivel_confianca: Nível de confiança
            
        Returns:
            VaR Cornish-Fisher
        """
        media = np.mean(self.retornos)
        desvio = np.std(self.retornos)
        assimetria = stats.skew(self.retornos)
        curtose_excesso = stats.kurtosis(self.retornos)
        
        z = stats.norm.ppf(nivel_confianca)
        
        # Expansão de Cornish-Fisher
        z_cf = z + (z**2 - 1) * assimetria / 6 + \
               (z**3 - 3*z) * curtose_excesso / 24 - \
               (2*z**3 - 5*z) * assimetria**2 / 36
        
        var = -(media - z_cf * desvio)
        return var
    
    def var_gpd(self, nivel_confianca: float, percentil_threshold: float = 0.90) -> dict:
        """
        Calcula VaR usando Distribuição de Pareto Generalizada (GPD).
        
        Args:
            nivel_confianca: Nível de confiança
            percentil_threshold: Percentil para threshold
            
        Returns:
            Dicionário com VaR e parâmetros estimados
        """
        # Usar perdas (retornos negativos)
        perdas = -self.retornos
        threshold = np.percentile(perdas, percentil_threshold * 100)
        excessos = perdas[perdas > threshold] - threshold
        
        if len(excessos) < 20:
            return {'var': self.var_historico(nivel_confianca), 
                    'metodo': 'fallback_historico'}
        
        # Estimar parâmetros GPD por máxima verossimilhança
        def log_verossimilhanca_neg(params):
            xi, sigma = params
            if sigma <= 0:
                return 1e10
            
            n = len(excessos)
            y = excessos / sigma
            
            if abs(xi) < 1e-10:
                ll = -n * np.log(sigma) - np.sum(y)
            else:
                base = 1 + xi * y
                if np.any(base <= 0):
                    return 1e10
                ll = -n * np.log(sigma) - (1 + 1/xi) * np.sum(np.log(base))
            
            return -ll
        
        # Estimativas iniciais
        media_exc = np.mean(excessos)
        var_exc = np.var(excessos)
        xi_init = 0.5 * (media_exc**2 / var_exc - 1)
        sigma_init = 0.5 * media_exc * (media_exc**2 / var_exc + 1)
        
        resultado = minimize(
            log_verossimilhanca_neg,
            x0=[np.clip(xi_init, -0.5, 2), max(sigma_init, 0.001)],
            method='Nelder-Mead'
        )
        
        xi, sigma = resultado.x
        
        # Calcular VaR
        n_total = len(perdas)
        n_excesso = len(excessos)
        prob_excesso = n_excesso / n_total
        
        p = (1 - nivel_confianca) / prob_excesso
        
        if p >= 1:
            var = threshold
        else:
            var = threshold + (sigma / xi) * (p**(-xi) - 1)
        
        return {
            'var': var,
            'threshold': threshold,
            'xi': xi,
            'sigma': sigma,
            'n_excessos': n_excesso,
            'metodo': 'gpd'
        }
    
    def calcular_todos_vars(self, nivel_confianca: float = 0.99) -> dict:
        """
        Calcula VaR usando todas as metodologias.
        
        Args:
            nivel_confianca: Nível de confiança
            
        Returns:
            Dicionário com todos os VaRs
        """
        resultado_gpd = self.var_gpd(nivel_confianca)
        
        resultados = {
            'nivel_confianca': nivel_confianca,
            'historico': self.var_historico(nivel_confianca),
            'normal': self.var_parametrico_normal(nivel_confianca),
            't_student': self.var_parametrico_t_student(nivel_confianca),
            'ewma': self.var_ewma(nivel_confianca),
            'cornish_fisher': self.var_cornish_fisher(nivel_confianca),
            'gpd': resultado_gpd['var'],
            'gpd_detalhes': resultado_gpd
        }
        
        self.resultados[nivel_confianca] = resultados
        return resultados
    
    def comparar_metodologias(self, niveis: list = None) -> pd.DataFrame:
        """
        Compara VaR entre diferentes metodologias e níveis.
        
        Args:
            niveis: Lista de níveis de confiança
            
        Returns:
            DataFrame com comparação
        """
        if niveis is None:
            niveis = NIVEIS_CONFIANCA
        
        comparacao = []
        
        for nivel in niveis:
            resultado = self.calcular_todos_vars(nivel)
            
            comparacao.append({
                'Nivel': f'{nivel*100:.1f}%',
                'Historico': resultado['historico'],
                'Normal': resultado['normal'],
                't_Student': resultado['t_student'],
                'EWMA': resultado['ewma'],
                'Cornish_Fisher': resultado['cornish_fisher'],
                'GPD': resultado['gpd']
            })
        
        return pd.DataFrame(comparacao)
    
    def imprimir_resultados(self, nivel_confianca: float = 0.99):
        """Imprime resultados do cálculo de VaR."""
        imprimir_separador("VALUE AT RISK - ANÁLISE COMPARATIVA")
        print(f"Autor: {AUTOR}\n")
        
        if nivel_confianca not in self.resultados:
            self.calcular_todos_vars(nivel_confianca)
        
        resultado = self.resultados[nivel_confianca]
        
        print(f"Nível de Confiança: {nivel_confianca*100:.1f}%")
        print(f"Número de Observações: {len(self.retornos)}")
        print(f"Janela de Estimação: {self.janela} dias\n")
        
        print("RESULTADOS POR METODOLOGIA:")
        print(f"  VaR Histórico:       {formatar_numero(resultado['historico']*100)}%")
        print(f"  VaR Normal:          {formatar_numero(resultado['normal']*100)}%")
        print(f"  VaR t-Student:       {formatar_numero(resultado['t_student']*100)}%")
        print(f"  VaR EWMA:            {formatar_numero(resultado['ewma']*100)}%")
        print(f"  VaR Cornish-Fisher:  {formatar_numero(resultado['cornish_fisher']*100)}%")
        print(f"  VaR GPD:             {formatar_numero(resultado['gpd']*100)}%")
        
        if resultado['gpd_detalhes']['metodo'] == 'gpd':
            print("\nDETALHES DA GPD:")
            gpd = resultado['gpd_detalhes']
            print(f"  Threshold:           {formatar_numero(gpd['threshold']*100)}%")
            print(f"  ξ (xi):              {formatar_numero(gpd['xi'])}")
            print(f"  σ (sigma):           {formatar_numero(gpd['sigma'])}")
            print(f"  N° Excessos:         {gpd['n_excessos']}")


class VaRRolante:
    """
    Calcula VaR de forma rolante para análise temporal.
    """
    
    def __init__(self, retornos: np.ndarray, janela: int = JANELA_ESTIMACAO):
        """
        Inicializa o calculador de VaR rolante.
        
        Args:
            retornos: Série de retornos
            janela: Janela de estimação
        """
        self.retornos = np.asarray(retornos)
        self.janela = janela
        
    def calcular_var_rolante(self, nivel_confianca: float, 
                             metodo: str = 'historico') -> np.ndarray:
        """
        Calcula VaR de forma rolante.
        
        Args:
            nivel_confianca: Nível de confiança
            metodo: Método de cálculo ('historico', 'normal', 'ewma')
            
        Returns:
            Array com VaR rolante
        """
        n = len(self.retornos)
        var_rolante = np.zeros(n - self.janela + 1)
        
        for t in range(self.janela - 1, n):
            janela_atual = self.retornos[t - self.janela + 1:t + 1]
            calc = CalculadorVaR(janela_atual, self.janela)
            
            if metodo == 'historico':
                var_rolante[t - self.janela + 1] = calc.var_historico(nivel_confianca)
            elif metodo == 'normal':
                var_rolante[t - self.janela + 1] = calc.var_parametrico_normal(nivel_confianca)
            elif metodo == 'ewma':
                var_rolante[t - self.janela + 1] = calc.var_ewma(nivel_confianca)
        
        return var_rolante


if __name__ == '__main__':
    # Teste do módulo
    np.random.seed(42)
    
    # Gerar retornos com cauda pesada (t-Student)
    retornos = np.random.standard_t(4, 2500) * 0.015
    
    # Criar calculador
    calculador = CalculadorVaR(retornos)
    
    # Calcular VaRs
    calculador.imprimir_resultados(0.99)
    
    # Comparar metodologias
    print("\n" + "="*80)
    print("COMPARAÇÃO ENTRE METODOLOGIAS")
    print("="*80)
    comparacao = calculador.comparar_metodologias([0.95, 0.99, 0.995])
    print(comparacao.to_string(index=False))
