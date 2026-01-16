# Modelo de Distribuições de Cauda Extra-Pesada para Risco de Mercado
# Autor: Luiz Tiago Wilcke
# Módulo: Expected Shortfall (ES) / Conditional Value at Risk (CVaR)

"""
Módulo para cálculo de Expected Shortfall usando diferentes metodologias.
ES representa a perda esperada dado que o VaR foi excedido.
"""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.integrate import quad
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configuracao.configuracao import (
    PRECISAO_DECIMAL, formatar_numero, imprimir_separador, AUTOR,
    NIVEIS_CONFIANCA, JANELA_ESTIMACAO
)


class CalculadorES:
    """
    Classe para cálculo de Expected Shortfall (CVaR).
    
    Atributos:
        retornos (np.ndarray): Série de retornos para análise
        janela (int): Janela de estimação
    """
    
    def __init__(self, retornos: np.ndarray, janela: int = JANELA_ESTIMACAO):
        """
        Inicializa o calculador de ES.
        
        Args:
            retornos: Array de retornos
            janela: Janela de estimação em dias
        """
        self.retornos = np.asarray(retornos)
        self.janela = janela
        self.resultados = {}
        
    def es_historico(self, nivel_confianca: float) -> float:
        """
        Calcula ES usando simulação histórica.
        
        Args:
            nivel_confianca: Nível de confiança
            
        Returns:
            ES histórico
        """
        quantil = 1 - nivel_confianca
        var = np.percentile(self.retornos, quantil * 100)
        
        perdas_alem_var = self.retornos[self.retornos <= var]
        
        if len(perdas_alem_var) > 0:
            es = -np.mean(perdas_alem_var)
        else:
            es = -var
        
        return es
    
    def es_parametrico_normal(self, nivel_confianca: float) -> float:
        """
        Calcula ES assumindo distribuição normal.
        
        Args:
            nivel_confianca: Nível de confiança
            
        Returns:
            ES normal (fórmula fechada)
        """
        media = np.mean(self.retornos)
        desvio = np.std(self.retornos)
        alpha = 1 - nivel_confianca
        
        # Fórmula fechada para ES normal
        z_alpha = stats.norm.ppf(alpha)
        es = -media + desvio * stats.norm.pdf(z_alpha) / alpha
        
        return es
    
    def es_parametrico_t_student(self, nivel_confianca: float) -> float:
        """
        Calcula ES assumindo distribuição t-Student.
        
        Args:
            nivel_confianca: Nível de confiança
            
        Returns:
            ES t-Student
        """
        # Estimar parâmetros
        params = stats.t.fit(self.retornos)
        gl, loc, escala = params
        alpha = 1 - nivel_confianca
        
        # Quantil da t
        t_alpha = stats.t.ppf(alpha, gl)
        
        # Fórmula para ES t-Student
        if gl > 1:
            coef = (gl + t_alpha**2) / (gl - 1) * stats.t.pdf(t_alpha, gl) / alpha
            es = -loc + escala * coef
        else:
            es = np.inf
        
        return es
    
    def es_gpd(self, nivel_confianca: float, 
               percentil_threshold: float = 0.90) -> dict:
        """
        Calcula ES usando Distribuição de Pareto Generalizada.
        
        Args:
            nivel_confianca: Nível de confiança
            percentil_threshold: Percentil para threshold
            
        Returns:
            Dicionário com ES e detalhes
        """
        from scipy.optimize import minimize
        
        # Usar perdas
        perdas = -self.retornos
        threshold = np.percentile(perdas, percentil_threshold * 100)
        excessos = perdas[perdas > threshold] - threshold
        
        if len(excessos) < 20:
            return {'es': self.es_historico(nivel_confianca),
                    'metodo': 'fallback_historico'}
        
        # Estimar parâmetros GPD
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
        
        # Calcular VaR primeiro
        n_total = len(perdas)
        n_excesso = len(excessos)
        prob_excesso = n_excesso / n_total
        
        p = (1 - nivel_confianca) / prob_excesso
        
        if p >= 1:
            var = threshold
        else:
            var = threshold + (sigma / xi) * (p**(-xi) - 1)
        
        # Calcular ES
        if xi < 1:
            es = var / (1 - xi) + (sigma - xi * threshold) / (1 - xi)
        else:
            es = np.inf
        
        return {
            'es': es,
            'var': var,
            'threshold': threshold,
            'xi': xi,
            'sigma': sigma,
            'n_excessos': n_excesso,
            'metodo': 'gpd'
        }
    
    def es_simulacao_monte_carlo(self, nivel_confianca: float, 
                                  n_simulacoes: int = 10000) -> float:
        """
        Calcula ES via simulação Monte Carlo.
        
        Args:
            nivel_confianca: Nível de confiança
            n_simulacoes: Número de simulações
            
        Returns:
            ES Monte Carlo
        """
        # Estimar parâmetros da t-Student
        params = stats.t.fit(self.retornos)
        gl, loc, escala = params
        
        # Simular retornos
        retornos_sim = stats.t.rvs(gl, loc, escala, size=n_simulacoes)
        
        # Calcular VaR e ES da simulação
        quantil = 1 - nivel_confianca
        var = np.percentile(retornos_sim, quantil * 100)
        
        perdas_extremas = retornos_sim[retornos_sim <= var]
        es = -np.mean(perdas_extremas)
        
        return es
    
    def calcular_todos_es(self, nivel_confianca: float = 0.99) -> dict:
        """
        Calcula ES usando todas as metodologias.
        
        Args:
            nivel_confianca: Nível de confiança
            
        Returns:
            Dicionário com todos os ES
        """
        resultado_gpd = self.es_gpd(nivel_confianca)
        
        resultados = {
            'nivel_confianca': nivel_confianca,
            'historico': self.es_historico(nivel_confianca),
            'normal': self.es_parametrico_normal(nivel_confianca),
            't_student': self.es_parametrico_t_student(nivel_confianca),
            'monte_carlo': self.es_simulacao_monte_carlo(nivel_confianca),
            'gpd': resultado_gpd['es'],
            'gpd_detalhes': resultado_gpd
        }
        
        self.resultados[nivel_confianca] = resultados
        return resultados
    
    def comparar_metodologias(self, niveis: list = None) -> pd.DataFrame:
        """
        Compara ES entre diferentes metodologias e níveis.
        
        Args:
            niveis: Lista de níveis de confiança
            
        Returns:
            DataFrame com comparação
        """
        if niveis is None:
            niveis = NIVEIS_CONFIANCA
        
        comparacao = []
        
        for nivel in niveis:
            resultado = self.calcular_todos_es(nivel)
            
            comparacao.append({
                'Nivel': f'{nivel*100:.1f}%',
                'Historico': resultado['historico'],
                'Normal': resultado['normal'],
                't_Student': resultado['t_student'],
                'Monte_Carlo': resultado['monte_carlo'],
                'GPD': resultado['gpd']
            })
        
        return pd.DataFrame(comparacao)
    
    def razao_es_var(self, nivel_confianca: float = 0.99) -> dict:
        """
        Calcula a razão ES/VaR para diferentes métodos.
        
        Args:
            nivel_confianca: Nível de confiança
            
        Returns:
            Dicionário com razões
        """
        from .var_calculator import CalculadorVaR
        
        calc_var = CalculadorVaR(self.retornos, self.janela)
        vars_resultado = calc_var.calcular_todos_vars(nivel_confianca)
        es_resultado = self.calcular_todos_es(nivel_confianca)
        
        razoes = {
            'historico': es_resultado['historico'] / vars_resultado['historico'],
            'normal': es_resultado['normal'] / vars_resultado['normal'],
            't_student': es_resultado['t_student'] / vars_resultado['t_student'],
            'gpd': es_resultado['gpd'] / vars_resultado['gpd']
        }
        
        return razoes
    
    def imprimir_resultados(self, nivel_confianca: float = 0.99):
        """Imprime resultados do cálculo de ES."""
        imprimir_separador("EXPECTED SHORTFALL - ANÁLISE COMPARATIVA")
        print(f"Autor: {AUTOR}\n")
        
        if nivel_confianca not in self.resultados:
            self.calcular_todos_es(nivel_confianca)
        
        resultado = self.resultados[nivel_confianca]
        
        print(f"Nível de Confiança: {nivel_confianca*100:.1f}%")
        print(f"Número de Observações: {len(self.retornos)}")
        print(f"Janela de Estimação: {self.janela} dias\n")
        
        print("RESULTADOS POR METODOLOGIA:")
        print(f"  ES Histórico:        {formatar_numero(resultado['historico']*100)}%")
        print(f"  ES Normal:           {formatar_numero(resultado['normal']*100)}%")
        print(f"  ES t-Student:        {formatar_numero(resultado['t_student']*100)}%")
        print(f"  ES Monte Carlo:      {formatar_numero(resultado['monte_carlo']*100)}%")
        print(f"  ES GPD:              {formatar_numero(resultado['gpd']*100)}%")
        
        if resultado['gpd_detalhes']['metodo'] == 'gpd':
            print("\nDETALHES DA GPD:")
            gpd = resultado['gpd_detalhes']
            print(f"  VaR Correspondente:  {formatar_numero(gpd['var']*100)}%")
            print(f"  ξ (xi):              {formatar_numero(gpd['xi'])}")
            print(f"  Razão ES/VaR:        {formatar_numero(gpd['es']/gpd['var'])}")


if __name__ == '__main__':
    # Teste do módulo
    np.random.seed(42)
    
    # Gerar retornos com cauda pesada
    retornos = np.random.standard_t(4, 2500) * 0.015
    
    # Criar calculador
    calculador = CalculadorES(retornos)
    
    # Calcular ES
    calculador.imprimir_resultados(0.99)
    
    # Comparação
    print("\n" + "="*80)
    print("COMPARAÇÃO ENTRE METODOLOGIAS")
    print("="*80)
    comparacao = calculador.comparar_metodologias([0.95, 0.99, 0.995])
    print(comparacao.to_string(index=False))
