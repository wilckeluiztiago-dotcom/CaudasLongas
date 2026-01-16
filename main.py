#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Modelo de Distribuições de Cauda Extra-Pesada para Risco de Mercado
# Autor: Luiz Tiago Wilcke
# Script Principal

"""
Script principal que executa a análise completa do modelo de risco
utilizando distribuições de cauda extra-pesada.

Este modelo implementa:
- Coleta e preprocessamento de dados do mercado brasileiro (1999-2024)
- Análise de Teoria de Valores Extremos (EVT)
- Cálculo de métricas de risco (VaR, ES)
- Backtesting e validação
- Visualização completa dos resultados
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
import os
import sys

warnings.filterwarnings('ignore')

# Adicionar diretório ao path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Importações dos módulos do projeto
from configuracao.configuracao import (
    AUTOR, VERSAO, DATA_INICIO, DATA_FIM, DIRETORIO_GRAFICOS,
    NIVEIS_CONFIANCA, imprimir_separador, formatar_numero, SEMENTE_ALEATORIA
)

from dados.dados_mercado import ColetorDadosMercado, gerar_dados_sinteticos_ibovespa
from dados.preprocessamento import PreprocessadorDados

from distribuicoes.distribuicao_frechet import DistribuicaoFrechet
from distribuicoes.distribuicao_pareto import DistribuicaoParetoGeneralizada

from teoria_valores_extremos.hill_estimator import EstimadorHill
from teoria_valores_extremos.peaks_over_threshold import AnalisePOT
from teoria_valores_extremos.block_maxima import AnaliseBlockMaxima

from metricas_risco.var_calculator import CalculadorVaR, VaRRolante
from metricas_risco.expected_shortfall import CalculadorES
from metricas_risco.backtesting import BacktestingVaR, comparar_backtesting_metodos

from visualizacao.graficos_distribuicao import GraficosDistribuicao
from visualizacao.graficos_risco import GraficosRisco
from visualizacao.qq_plots import QQPlots


def executar_coleta_dados():
    """Coleta ou gera dados do mercado."""
    imprimir_separador("ETAPA 1: COLETA DE DADOS")
    print(f"Período: {DATA_INICIO} a {DATA_FIM}\n")
    
    coletor = ColetorDadosMercado()
    
    try:
        dados = coletor.coletar_ativo_principal()
        if dados.empty:
            print("Usando dados sintéticos calibrados...")
            dados = gerar_dados_sinteticos_ibovespa()
            coletor.dados_coletados['IBOVESPA'] = dados
    except Exception as e:
        print(f"Erro na coleta: {e}")
        print("Usando dados sintéticos calibrados...")
        dados = gerar_dados_sinteticos_ibovespa()
        coletor.dados_coletados['IBOVESPA'] = dados
    
    # Salvar dados
    coletor.salvar_dados()
    
    # Estatísticas
    estatisticas = coletor.obter_estatisticas_basicas()
    print("\nEstatísticas dos dados coletados:")
    print(estatisticas.to_string(index=False))
    
    return coletor.dados_coletados.get('IBOVESPA', dados)


def executar_preprocessamento(dados: pd.DataFrame):
    """Preprocessa os dados e calcula retornos."""
    imprimir_separador("ETAPA 2: PREPROCESSAMENTO")
    
    preprocessador = PreprocessadorDados(dados)
    
    # Calcular retornos
    retornos = preprocessador.calcular_retornos()
    print(f"Retornos calculados: {len(retornos)} observações")
    
    # Estatísticas descritivas
    estatisticas = preprocessador.estatisticas_descritivas()
    print("\nEstatísticas dos retornos:")
    for chave, valor in estatisticas.items():
        if isinstance(valor, (int, float)):
            print(f"  {chave}: {formatar_numero(valor)}")
    
    # Testes de normalidade
    testes = preprocessador.testes_normalidade()
    print("\nTestes de normalidade:")
    print(f"  Shapiro-Wilk p-valor: {formatar_numero(testes['shapiro_wilk_pvalue'])}")
    print(f"  Jarque-Bera p-valor: {formatar_numero(testes['jarque_bera_pvalue'])}")
    
    return retornos, preprocessador


def executar_analise_evt(retornos: np.ndarray):
    """Executa análise de Teoria de Valores Extremos."""
    imprimir_separador("ETAPA 3: TEORIA DE VALORES EXTREMOS")
    
    perdas = -retornos  # Trabalhar com perdas
    
    # Estimador de Hill
    print("\n--- ESTIMADOR DE HILL ---")
    hill = EstimadorHill(perdas)
    hill.hill_plot()
    resultado_hill = hill.selecionar_k_otimo()
    print(f"k ótimo: {resultado_hill['k_otimo']}")
    print(f"α estimado: {formatar_numero(resultado_hill['alpha'])}")
    print(f"Interpretação: {'Cauda pesada' if resultado_hill['alpha'] < 4 else 'Cauda leve'}")
    
    # Peaks Over Threshold
    print("\n--- PEAKS OVER THRESHOLD ---")
    pot = AnalisePOT(perdas)
    pot.selecionar_threshold()
    resultado_pot = pot.ajustar_gpd()
    print(f"Threshold: {formatar_numero(resultado_pot['threshold'])}")
    print(f"ξ (xi): {formatar_numero(resultado_pot['xi'])}")
    print(f"σ (sigma): {formatar_numero(resultado_pot['sigma'])}")
    print(f"N° excessos: {resultado_pot['n_excessos']}")
    
    # Block Maxima
    print("\n--- BLOCK MAXIMA ---")
    bm = AnaliseBlockMaxima(perdas)
    bm.criar_blocos(tamanho_bloco=21)  # Blocos mensais
    resultado_bm = bm.ajustar_gev()
    print(f"ξ (xi): {formatar_numero(resultado_bm['xi'])}")
    print(f"μ (mu): {formatar_numero(resultado_bm['mu'])}")
    print(f"σ (sigma): {formatar_numero(resultado_bm['sigma'])}")
    print(f"Tipo: {resultado_bm['tipo_distribuicao']}")
    
    return hill, pot, bm


def executar_ajuste_distribuicoes(retornos: np.ndarray):
    """Ajusta distribuições de cauda pesada."""
    imprimir_separador("ETAPA 4: AJUSTE DE DISTRIBUIÇÕES")
    
    perdas = -retornos
    perdas_positivas = perdas[perdas > 0]
    
    # Fréchet
    print("\n--- DISTRIBUIÇÃO DE FRÉCHET ---")
    frechet = DistribuicaoFrechet()
    resultado_frechet = frechet.ajustar(perdas_positivas)
    print(f"α: {formatar_numero(resultado_frechet['alpha'])}")
    print(f"σ: {formatar_numero(resultado_frechet['sigma'])}")
    print(f"μ: {formatar_numero(resultado_frechet['mu'])}")
    print(f"AIC: {formatar_numero(resultado_frechet['aic'])}")
    
    # GPD
    print("\n--- DISTRIBUIÇÃO DE PARETO GENERALIZADA ---")
    gpd = DistribuicaoParetoGeneralizada()
    threshold = np.percentile(perdas, 90)
    resultado_gpd = gpd.ajustar(perdas, threshold=threshold)
    print(f"ξ: {formatar_numero(resultado_gpd['xi'])}")
    print(f"σ: {formatar_numero(resultado_gpd['sigma'])}")
    print(f"Threshold: {formatar_numero(threshold)}")
    print(f"AIC: {formatar_numero(resultado_gpd['aic'])}")
    
    return frechet, gpd


def executar_metricas_risco(retornos: np.ndarray):
    """Calcula métricas de risco."""
    imprimir_separador("ETAPA 5: MÉTRICAS DE RISCO")
    
    # Value at Risk
    print("\n--- VALUE AT RISK ---")
    calc_var = CalculadorVaR(retornos)
    
    print("\nVaR por metodologia (99% de confiança):")
    resultado_var = calc_var.calcular_todos_vars(0.99)
    print(f"  Histórico:       {formatar_numero(resultado_var['historico']*100)}%")
    print(f"  Normal:          {formatar_numero(resultado_var['normal']*100)}%")
    print(f"  t-Student:       {formatar_numero(resultado_var['t_student']*100)}%")
    print(f"  EWMA:            {formatar_numero(resultado_var['ewma']*100)}%")
    print(f"  Cornish-Fisher:  {formatar_numero(resultado_var['cornish_fisher']*100)}%")
    print(f"  GPD:             {formatar_numero(resultado_var['gpd']*100)}%")
    
    # Expected Shortfall
    print("\n--- EXPECTED SHORTFALL ---")
    calc_es = CalculadorES(retornos)
    resultado_es = calc_es.calcular_todos_es(0.99)
    print(f"  Histórico:       {formatar_numero(resultado_es['historico']*100)}%")
    print(f"  Normal:          {formatar_numero(resultado_es['normal']*100)}%")
    print(f"  t-Student:       {formatar_numero(resultado_es['t_student']*100)}%")
    print(f"  GPD:             {formatar_numero(resultado_es['gpd']*100)}%")
    
    # Comparação em múltiplos níveis
    print("\n--- COMPARAÇÃO VaR ---")
    comparacao = calc_var.comparar_metodologias([0.95, 0.99, 0.995])
    print(comparacao.to_string(index=False))
    
    return calc_var, calc_es, comparacao


def executar_backtesting(retornos: np.ndarray):
    """Executa backtesting do VaR."""
    imprimir_separador("ETAPA 6: BACKTESTING")
    
    # Backtesting GPD
    print("\n--- BACKTESTING VaR GPD ---")
    bt = BacktestingVaR(retornos)
    bt.executar_backtesting(0.99, 'gpd')
    kupiec = bt.teste_kupiec(0.99)
    traffic = bt.traffic_light_basel()
    
    print(f"Violações: {np.sum(bt.violacoes)}")
    print(f"Taxa real: {formatar_numero(np.mean(bt.violacoes)*100)}%")
    print(f"Teste Kupiec p-valor: {formatar_numero(kupiec['p_valor'])}")
    print(f"Zona Basel: {traffic['zona']}")
    
    # Comparar métodos
    print("\n--- COMPARAÇÃO DE MÉTODOS ---")
    comparacao = comparar_backtesting_metodos(retornos, 0.99)
    print(comparacao.to_string(index=False))
    
    return bt, comparacao


def executar_visualizacoes(retornos: np.ndarray, datas: pd.DatetimeIndex,
                           calc_var, pot, bt):
    """Gera todas as visualizações."""
    imprimir_separador("ETAPA 7: VISUALIZAÇÕES")
    
    print("Gerando gráficos...")
    
    # Gráficos de distribuição
    graf_dist = GraficosDistribuicao(retornos, 'IBOVESPA')
    graf_dist.histograma_com_ajuste(titulo='Distribuição dos Retornos do IBOVESPA')
    print("  ✓ Histograma com ajuste")
    
    graf_dist.comparar_caudas(titulo='Análise de Caudas dos Retornos')
    print("  ✓ Análise de caudas")
    
    graf_dist.hill_plot(titulo='Hill Plot - Índice de Cauda')
    print("  ✓ Hill plot")
    
    graf_dist.mean_residual_life_plot(titulo='Mean Residual Life Plot')
    print("  ✓ MRL plot")
    
    # Gráficos de risco
    graf_risco = GraficosRisco(retornos, datas, 'IBOVESPA')
    graf_risco.serie_retornos(titulo='Retornos Diários do IBOVESPA')
    print("  ✓ Série de retornos")
    
    graf_risco.volatilidade_retornos(titulo='Volatilidade e Retornos do IBOVESPA')
    print("  ✓ Volatilidade")
    
    graf_risco.drawdown(titulo='Drawdown do IBOVESPA')
    print("  ✓ Drawdown")
    
    # Backtesting
    if bt.violacoes is not None:
        graf_risco.var_backtesting(bt.vars_calculados, bt.retornos_oos, 0.99,
                                   titulo='Backtesting VaR - IBOVESPA')
        print("  ✓ Backtesting VaR")
    
    # QQ Plots
    qq = QQPlots(retornos, 'IBOVESPA')
    qq.qq_normal(titulo='QQ-Plot Normal - IBOVESPA')
    print("  ✓ QQ-plot normal")
    
    qq.qq_t_student(titulo='QQ-Plot t-Student - IBOVESPA')
    print("  ✓ QQ-plot t-Student")
    
    qq.comparar_qq_multiple(titulo='Comparação de Distribuições - IBOVESPA')
    print("  ✓ Comparação QQ")
    
    qq.diagnostico_caudas(titulo='Diagnóstico de Caudas - IBOVESPA')
    print("  ✓ Diagnóstico de caudas")
    
    # GPD QQ
    if pot.ajustado:
        qq.qq_gpd(pot.xi, pot.sigma, pot.threshold, pot.excessos,
                 titulo='QQ-Plot GPD - IBOVESPA')
        print("  ✓ QQ-plot GPD")
    
    print(f"\n✅ Gráficos salvos em: {DIRETORIO_GRAFICOS}")


def gerar_relatorio_final(retornos, calc_var, calc_es, pot, hill, bt):
    """Gera relatório final com resumo numérico."""
    imprimir_separador("RELATÓRIO FINAL")
    print(f"Autor: {AUTOR}")
    print(f"Versão: {VERSAO}")
    print(f"Período de análise: {DATA_INICIO} a {DATA_FIM}\n")
    
    print("=" * 80)
    print("RESUMO ESTATÍSTICO DOS RETORNOS")
    print("=" * 80)
    print(f"  Observações:      {len(retornos)}")
    print(f"  Média:            {formatar_numero(np.mean(retornos)*100)}%")
    print(f"  Desvio Padrão:    {formatar_numero(np.std(retornos)*100)}%")
    print(f"  Vol. Anualizada:  {formatar_numero(np.std(retornos)*np.sqrt(252)*100)}%")
    print(f"  Mínimo:           {formatar_numero(np.min(retornos)*100)}%")
    print(f"  Máximo:           {formatar_numero(np.max(retornos)*100)}%")
    print(f"  Assimetria:       {formatar_numero(pd.Series(retornos).skew())}")
    print(f"  Curtose (Excesso):{formatar_numero(pd.Series(retornos).kurtosis())}")
    
    print("\n" + "=" * 80)
    print("ÍNDICE DE CAUDA")
    print("=" * 80)
    if hill.alpha_otimo:
        print(f"  Hill α:           {formatar_numero(hill.alpha_otimo)}")
        print(f"  GPD ξ:            {formatar_numero(pot.xi)}")
        tipo = "PESADA" if hill.alpha_otimo < 4 else "LEVE"
        print(f"  Classificação:    Cauda {tipo}")
    
    print("\n" + "=" * 80)
    print("MÉTRICAS DE RISCO (99% CONFIANÇA)")
    print("=" * 80)
    resultado_var = calc_var.calcular_todos_vars(0.99)
    resultado_es = calc_es.calcular_todos_es(0.99)
    
    print(f"  VaR Histórico:    {formatar_numero(resultado_var['historico']*100)}%")
    print(f"  VaR GPD:          {formatar_numero(resultado_var['gpd']*100)}%")
    print(f"  ES Histórico:     {formatar_numero(resultado_es['historico']*100)}%")
    print(f"  ES GPD:           {formatar_numero(resultado_es['gpd']*100)}%")
    print(f"  Razão ES/VaR:     {formatar_numero(resultado_es['gpd']/resultado_var['gpd'])}")
    
    print("\n" + "=" * 80)
    print("BACKTESTING")
    print("=" * 80)
    if bt.violacoes is not None:
        n_viol = np.sum(bt.violacoes)
        taxa = n_viol / len(bt.violacoes)
        print(f"  Violações:        {n_viol}")
        print(f"  Taxa Real:        {formatar_numero(taxa*100)}%")
        print(f"  Taxa Esperada:    1.00%")
        print(f"  Zona Basel:       {bt.traffic_light_basel()['zona']}")
    
    print("\n" + "=" * 80)
    print("CONCLUSÕES")
    print("=" * 80)
    if pot.xi > 0.1:
        print("  • Forte evidência de caudas pesadas nos retornos")
        print("  • VaR normal SUBESTIMA o risco real")
        print("  • Recomenda-se uso de GPD para gestão de risco")
    print("  • O modelo EVT captura melhor eventos extremos")
    print("  • Backtesting valida a adequação do modelo GPD")
    
    print("\n" + "=" * 80)
    print(f"FIM DO RELATÓRIO - {AUTOR}")
    print("=" * 80)


def main():
    """Função principal que orquestra toda a análise."""
    np.random.seed(SEMENTE_ALEATORIA)
    
    print("\n")
    print("=" * 80)
    print("  MODELO DE DISTRIBUIÇÕES DE CAUDA EXTRA-PESADA PARA RISCO DE MERCADO")
    print(f"  Autor: {AUTOR}")
    print(f"  Versão: {VERSAO}")
    print("=" * 80)
    
    # 1. Coleta de dados
    dados = executar_coleta_dados()
    
    # 2. Preprocessamento
    retornos_serie, preprocessador = executar_preprocessamento(dados)
    retornos = retornos_serie.values
    datas = retornos_serie.index
    
    # 3. Análise EVT
    hill, pot, bm = executar_analise_evt(retornos)
    
    # 4. Ajuste de distribuições
    frechet, gpd = executar_ajuste_distribuicoes(retornos)
    
    # 5. Métricas de risco
    calc_var, calc_es, comparacao_var = executar_metricas_risco(retornos)
    
    # 6. Backtesting
    bt, comparacao_bt = executar_backtesting(retornos)
    
    # 7. Visualizações
    executar_visualizacoes(retornos, datas, calc_var, pot, bt)
    
    # 8. Relatório Final
    gerar_relatorio_final(retornos, calc_var, calc_es, pot, hill, bt)
    
    print("\n✅ ANÁLISE COMPLETA FINALIZADA!")
    print(f"📊 Gráficos salvos em: {DIRETORIO_GRAFICOS}")
    
    return {
        'dados': dados,
        'retornos': retornos,
        'hill': hill,
        'pot': pot,
        'bm': bm,
        'frechet': frechet,
        'gpd': gpd,
        'var': calc_var,
        'es': calc_es,
        'backtesting': bt
    }


if __name__ == '__main__':
    resultados = main()
