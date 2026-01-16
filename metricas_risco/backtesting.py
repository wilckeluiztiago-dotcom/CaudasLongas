# Modelo de Distribuições de Cauda Extra-Pesada para Risco de Mercado
# Autor: Luiz Tiago Wilcke
# Módulo: Backtesting de VaR

"""
Módulo para backtesting e validação de modelos de VaR.
Implementa testes de Kupiec, Christoffersen e outros.
"""

import numpy as np
import pandas as pd
from scipy import stats
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configuracao.configuracao import (
    PRECISAO_DECIMAL, formatar_numero, imprimir_separador, AUTOR,
    JANELA_ESTIMACAO, JANELA_BACKTESTING
)
from metricas_risco.var_calculator import CalculadorVaR


class BacktestingVaR:
    """
    Classe para backtesting de modelos de VaR.
    
    Implementa:
    - Teste de Kupiec (POF Test)
    - Teste de Christoffersen (Independência)
    - Teste de Basel Traffic Light
    """
    
    def __init__(self, retornos: np.ndarray, janela_estimacao: int = JANELA_ESTIMACAO):
        """
        Inicializa o backtesting.
        
        Args:
            retornos: Série de retornos
            janela_estimacao: Janela para estimação do VaR
        """
        self.retornos = np.asarray(retornos)
        self.janela_estimacao = janela_estimacao
        self.violacoes = None
        self.vars_calculados = None
        self.resultados_testes = {}
        
    def executar_backtesting(self, nivel_confianca: float, 
                             metodo: str = 'historico') -> dict:
        """
        Executa backtesting do VaR.
        
        Args:
            nivel_confianca: Nível de confiança do VaR
            metodo: Método de cálculo ('historico', 'normal', 'gpd', etc)
            
        Returns:
            Dicionário com resultados do backtesting
        """
        n = len(self.retornos)
        n_out_of_sample = n - self.janela_estimacao
        
        vars_calculados = np.zeros(n_out_of_sample)
        retornos_oos = np.zeros(n_out_of_sample)
        violacoes = np.zeros(n_out_of_sample, dtype=bool)
        
        for t in range(self.janela_estimacao, n):
            idx = t - self.janela_estimacao
            
            # Janela de estimação
            janela = self.retornos[t - self.janela_estimacao:t]
            calc = CalculadorVaR(janela)
            
            # Calcular VaR
            if metodo == 'historico':
                var = calc.var_historico(nivel_confianca)
            elif metodo == 'normal':
                var = calc.var_parametrico_normal(nivel_confianca)
            elif metodo == 't_student':
                var = calc.var_parametrico_t_student(nivel_confianca)
            elif metodo == 'ewma':
                var = calc.var_ewma(nivel_confianca)
            elif metodo == 'gpd':
                resultado_gpd = calc.var_gpd(nivel_confianca)
                var = resultado_gpd['var']
            elif metodo == 'cornish_fisher':
                var = calc.var_cornish_fisher(nivel_confianca)
            else:
                var = calc.var_historico(nivel_confianca)
            
            vars_calculados[idx] = var
            retornos_oos[idx] = self.retornos[t]
            violacoes[idx] = -self.retornos[t] > var  # Violação se perda > VaR
        
        self.vars_calculados = vars_calculados
        self.retornos_oos = retornos_oos
        self.violacoes = violacoes
        
        # Estatísticas básicas
        num_violacoes = np.sum(violacoes)
        taxa_violacao_esperada = 1 - nivel_confianca
        taxa_violacao_real = num_violacoes / n_out_of_sample
        
        return {
            'num_violacoes': num_violacoes,
            'num_observacoes': n_out_of_sample,
            'taxa_esperada': taxa_violacao_esperada,
            'taxa_real': taxa_violacao_real,
            'razao_violacoes': taxa_violacao_real / taxa_violacao_esperada,
            'metodo': metodo,
            'nivel_confianca': nivel_confianca
        }
    
    def teste_kupiec(self, nivel_confianca: float = 0.99) -> dict:
        """
        Teste de Kupiec (Proportion of Failures - POF).
        
        Testa H0: taxa de violações = taxa esperada
        
        Args:
            nivel_confianca: Nível de confiança do VaR
            
        Returns:
            Resultados do teste
        """
        if self.violacoes is None:
            raise ValueError("Execute backtesting primeiro")
        
        n = len(self.violacoes)
        x = np.sum(self.violacoes)  # Número de violações
        p_esperado = 1 - nivel_confianca
        p_observado = x / n
        
        # Estatística LR de Kupiec
        if x == 0:
            lr = 2 * n * np.log(1 / (1 - p_esperado))
        elif x == n:
            lr = 2 * n * np.log(1 / p_esperado)
        else:
            lr_parte1 = 2 * (x * np.log(p_observado / p_esperado))
            lr_parte2 = 2 * ((n - x) * np.log((1 - p_observado) / (1 - p_esperado)))
            lr = lr_parte1 + lr_parte2
        
        # p-valor (distribuição chi-quadrado com 1 gl)
        p_valor = 1 - stats.chi2.cdf(lr, 1)
        
        resultado = {
            'nome_teste': 'Kupiec (POF)',
            'estatistica': lr,
            'p_valor': p_valor,
            'graus_liberdade': 1,
            'decisao': 'Rejeitar H0' if p_valor < 0.05 else 'Não Rejeitar H0',
            'n_violacoes': x,
            'n_observacoes': n,
            'taxa_esperada': p_esperado,
            'taxa_observada': p_observado
        }
        
        self.resultados_testes['kupiec'] = resultado
        return resultado
    
    def teste_christoffersen(self) -> dict:
        """
        Teste de Christoffersen para independência das violações.
        
        Testa se violações são independentes (não agrupadas).
        
        Returns:
            Resultados do teste
        """
        if self.violacoes is None:
            raise ValueError("Execute backtesting primeiro")
        
        # Contagem de transições
        n00 = n01 = n10 = n11 = 0
        
        for t in range(1, len(self.violacoes)):
            if not self.violacoes[t-1] and not self.violacoes[t]:
                n00 += 1
            elif not self.violacoes[t-1] and self.violacoes[t]:
                n01 += 1
            elif self.violacoes[t-1] and not self.violacoes[t]:
                n10 += 1
            else:  # self.violacoes[t-1] and self.violacoes[t]
                n11 += 1
        
        # Probabilidades de transição
        pi01 = n01 / (n00 + n01) if (n00 + n01) > 0 else 0
        pi11 = n11 / (n10 + n11) if (n10 + n11) > 0 else 0
        pi = (n01 + n11) / (n00 + n01 + n10 + n11)
        
        # Estatística LR de independência
        # Evitar log(0)
        epsilon = 1e-10
        
        lr_independencia = 0
        if n00 > 0:
            lr_independencia += n00 * np.log((1 - pi) / (1 - pi01 + epsilon) + epsilon)
        if n01 > 0:
            lr_independencia += n01 * np.log(pi / (pi01 + epsilon) + epsilon)
        if n10 > 0:
            lr_independencia += n10 * np.log((1 - pi) / (1 - pi11 + epsilon) + epsilon)
        if n11 > 0:
            lr_independencia += n11 * np.log(pi / (pi11 + epsilon) + epsilon)
        
        lr_independencia = -2 * lr_independencia
        
        # p-valor
        p_valor = 1 - stats.chi2.cdf(abs(lr_independencia), 1)
        
        resultado = {
            'nome_teste': 'Christoffersen (Independência)',
            'estatistica': lr_independencia,
            'p_valor': p_valor,
            'graus_liberdade': 1,
            'decisao': 'Rejeitar H0' if p_valor < 0.05 else 'Não Rejeitar H0',
            'n00': n00, 'n01': n01, 'n10': n10, 'n11': n11,
            'prob_violacao_apos_nao_violacao': pi01,
            'prob_violacao_apos_violacao': pi11
        }
        
        self.resultados_testes['christoffersen'] = resultado
        return resultado
    
    def teste_combinado_christoffersen(self, nivel_confianca: float) -> dict:
        """
        Teste combinado de Christoffersen (cobertura e independência).
        
        Args:
            nivel_confianca: Nível de confiança do VaR
            
        Returns:
            Resultados do teste combinado
        """
        resultado_kupiec = self.teste_kupiec(nivel_confianca)
        resultado_indep = self.teste_christoffersen()
        
        lr_combinado = resultado_kupiec['estatistica'] + resultado_indep['estatistica']
        p_valor = 1 - stats.chi2.cdf(lr_combinado, 2)
        
        resultado = {
            'nome_teste': 'Christoffersen Combinado',
            'estatistica': lr_combinado,
            'p_valor': p_valor,
            'graus_liberdade': 2,
            'decisao': 'Rejeitar H0' if p_valor < 0.05 else 'Não Rejeitar H0',
            'lr_cobertura': resultado_kupiec['estatistica'],
            'lr_independencia': resultado_indep['estatistica']
        }
        
        self.resultados_testes['combinado'] = resultado
        return resultado
    
    def traffic_light_basel(self) -> dict:
        """
        Teste de Traffic Light do Comitê de Basileia.
        
        Classifica o modelo em zonas verde, amarela ou vermelha
        baseado no número de exceções em 250 dias.
        
        Returns:
            Resultado do teste
        """
        if self.violacoes is None:
            raise ValueError("Execute backtesting primeiro")
        
        # Considera últimos 250 dias (ou todos se menos)
        n_dias = min(len(self.violacoes), 250)
        violacoes_250 = self.violacoes[-n_dias:]
        n_excecoes = np.sum(violacoes_250)
        
        # Limites do Basel para VaR 99%
        if n_excecoes <= 4:
            zona = 'VERDE'
            multiplicador = 0.00
            descricao = 'Modelo preciso, nenhuma ação necessária'
        elif n_excecoes <= 9:
            zona = 'AMARELA'
            multiplicador = min(0.4 + 0.1 * (n_excecoes - 4), 0.85)
            descricao = 'Modelo impreciso, investigação recomendada'
        else:
            zona = 'VERMELHA'
            multiplicador = 1.00
            descricao = 'Modelo problemático, ação corretiva necessária'
        
        resultado = {
            'nome_teste': 'Basel Traffic Light',
            'zona': zona,
            'cor': zona,
            'n_excecoes': n_excecoes,
            'n_dias': n_dias,
            'multiplicador_capital': multiplicador,
            'descricao': descricao,
            'fator_capital': 3 + multiplicador  # Fator total de capital
        }
        
        self.resultados_testes['traffic_light'] = resultado
        return resultado
    
    def imprimir_resultados(self, nivel_confianca: float = 0.99):
        """Imprime resultados do backtesting."""
        imprimir_separador("BACKTESTING DE VALUE AT RISK")
        print(f"Autor: {AUTOR}\n")
        
        if self.violacoes is None:
            print("Nenhum backtesting executado.")
            return
        
        print(f"Nível de Confiança: {nivel_confianca*100:.1f}%")
        print(f"Observações Out-of-Sample: {len(self.violacoes)}")
        print(f"Janela de Estimação: {self.janela_estimacao} dias\n")
        
        # Estatísticas básicas
        n_viol = np.sum(self.violacoes)
        taxa = n_viol / len(self.violacoes)
        print("ESTATÍSTICAS BÁSICAS:")
        print(f"  Número de Violações:     {n_viol}")
        print(f"  Taxa de Violação Real:   {formatar_numero(taxa*100)}%")
        print(f"  Taxa de Violação Esperada: {formatar_numero((1-nivel_confianca)*100)}%")
        print(f"  Razão (Real/Esperada):   {formatar_numero(taxa/(1-nivel_confianca))}")
        
        # Teste de Kupiec
        print("\nTESTE DE KUPIEC (POF):")
        kupiec = self.teste_kupiec(nivel_confianca)
        print(f"  Estatística LR:          {formatar_numero(kupiec['estatistica'])}")
        print(f"  p-valor:                 {formatar_numero(kupiec['p_valor'])}")
        print(f"  Decisão (5%):            {kupiec['decisao']}")
        
        # Teste de Christoffersen
        print("\nTESTE DE CHRISTOFFERSEN (INDEPENDÊNCIA):")
        chris = self.teste_christoffersen()
        print(f"  Estatística LR:          {formatar_numero(chris['estatistica'])}")
        print(f"  p-valor:                 {formatar_numero(chris['p_valor'])}")
        print(f"  Decisão (5%):            {chris['decisao']}")
        print(f"  P(viol|não-viol):        {formatar_numero(chris['prob_violacao_apos_nao_violacao'])}")
        print(f"  P(viol|viol):            {formatar_numero(chris['prob_violacao_apos_violacao'])}")
        
        # Traffic Light
        print("\nTESTE TRAFFIC LIGHT (BASILEIA):")
        tl = self.traffic_light_basel()
        print(f"  Zona:                    {tl['zona']}")
        print(f"  Exceções em {tl['n_dias']} dias:   {tl['n_excecoes']}")
        print(f"  Multiplicador Capital:   {formatar_numero(tl['multiplicador_capital'])}")
        print(f"  Fator Total de Capital:  {formatar_numero(tl['fator_capital'])}")
        print(f"  Descrição:               {tl['descricao']}")


def comparar_backtesting_metodos(retornos: np.ndarray, 
                                  nivel_confianca: float = 0.99,
                                  metodos: list = None) -> pd.DataFrame:
    """
    Compara backtesting de múltiplos métodos de VaR.
    
    Args:
        retornos: Série de retornos
        nivel_confianca: Nível de confiança
        metodos: Lista de métodos para comparar
        
    Returns:
        DataFrame com comparação
    """
    if metodos is None:
        metodos = ['historico', 'normal', 't_student', 'ewma', 'gpd']
    
    resultados = []
    
    for metodo in metodos:
        bt = BacktestingVaR(retornos)
        stats_basicas = bt.executar_backtesting(nivel_confianca, metodo)
        kupiec = bt.teste_kupiec(nivel_confianca)
        tl = bt.traffic_light_basel()
        
        resultados.append({
            'Metodo': metodo.replace('_', ' ').title(),
            'Violacoes': stats_basicas['num_violacoes'],
            'Taxa_Real': stats_basicas['taxa_real'],
            'Razao': stats_basicas['razao_violacoes'],
            'Kupiec_pvalor': kupiec['p_valor'],
            'Zona_Basel': tl['zona']
        })
    
    return pd.DataFrame(resultados)


if __name__ == '__main__':
    # Teste do módulo
    np.random.seed(42)
    
    # Gerar retornos com cauda pesada
    retornos = np.random.standard_t(4, 2500) * 0.015
    
    # Backtesting
    bt = BacktestingVaR(retornos)
    bt.executar_backtesting(0.99, 'gpd')
    bt.imprimir_resultados(0.99)
    
    # Comparar métodos
    print("\n" + "="*80)
    print("COMPARAÇÃO DE MÉTODOS")
    print("="*80)
    comparacao = comparar_backtesting_metodos(retornos, 0.99)
    print(comparacao.to_string(index=False))
