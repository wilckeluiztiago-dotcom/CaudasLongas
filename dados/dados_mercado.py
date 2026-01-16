# Modelo de Distribuições de Cauda Extra-Pesada para Risco de Mercado
# Autor: Luiz Tiago Wilcke
# Módulo: Coleta de Dados do Mercado

"""
Módulo para coleta e armazenamento de dados do mercado financeiro brasileiro.
Utiliza Yahoo Finance para obter dados históricos de 1999 a 2024.
"""

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime
import warnings
import os
import sys

# Adicionar diretório pai ao path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configuracao.configuracao import (
    ATIVOS, DATA_INICIO, DATA_FIM, TICKER_PRINCIPAL,
    DIRETORIO_DADOS, imprimir_separador, AUTOR
)

warnings.filterwarnings('ignore')


class ColetorDadosMercado:
    """
    Classe para coleta de dados do mercado financeiro brasileiro.
    
    Atributos:
        data_inicio (str): Data inicial para coleta
        data_fim (str): Data final para coleta
        ativos (dict): Dicionário de ativos para coleta
    """
    
    def __init__(self, data_inicio: str = DATA_INICIO, data_fim: str = DATA_FIM):
        """
        Inicializa o coletor de dados.
        
        Args:
            data_inicio: Data inicial no formato 'YYYY-MM-DD'
            data_fim: Data final no formato 'YYYY-MM-DD'
        """
        self.data_inicio = data_inicio
        self.data_fim = data_fim
        self.ativos = ATIVOS
        self.dados_coletados = {}
        
    def coletar_ativo(self, nome: str, ticker: str) -> pd.DataFrame:
        """
        Coleta dados históricos de um ativo específico.
        
        Args:
            nome: Nome descritivo do ativo
            ticker: Símbolo do ativo no Yahoo Finance
            
        Returns:
            DataFrame com dados históricos do ativo
        """
        try:
            print(f"  Coletando dados de {nome} ({ticker})...")
            
            ativo = yf.Ticker(ticker)
            dados = ativo.history(start=self.data_inicio, end=self.data_fim)
            
            if dados.empty:
                print(f"    AVISO: Nenhum dado encontrado para {nome}")
                return pd.DataFrame()
            
            # Renomear colunas para português
            dados = dados.rename(columns={
                'Open': 'Abertura',
                'High': 'Maxima',
                'Low': 'Minima',
                'Close': 'Fechamento',
                'Volume': 'Volume',
                'Dividends': 'Dividendos',
                'Stock Splits': 'Desdobramentos'
            })
            
            # Adicionar informações do ativo
            dados['Ativo'] = nome
            dados['Ticker'] = ticker
            
            print(f"    Coletados {len(dados)} registros de {dados.index.min().date()} a {dados.index.max().date()}")
            
            return dados
            
        except Exception as e:
            print(f"    ERRO ao coletar {nome}: {str(e)}")
            return pd.DataFrame()
    
    def coletar_todos_ativos(self) -> dict:
        """
        Coleta dados de todos os ativos configurados.
        
        Returns:
            Dicionário com DataFrames de cada ativo
        """
        imprimir_separador("COLETA DE DADOS DO MERCADO BRASILEIRO")
        print(f"Período: {self.data_inicio} a {self.data_fim}")
        print(f"Autor: {AUTOR}\n")
        
        for nome, ticker in self.ativos.items():
            dados = self.coletar_ativo(nome, ticker)
            if not dados.empty:
                self.dados_coletados[nome] = dados
        
        print(f"\nTotal de ativos coletados: {len(self.dados_coletados)}")
        return self.dados_coletados
    
    def coletar_ativo_principal(self) -> pd.DataFrame:
        """
        Coleta apenas o ativo principal (IBOVESPA).
        
        Returns:
            DataFrame com dados do ativo principal
        """
        imprimir_separador("COLETA DO ATIVO PRINCIPAL")
        
        for nome, ticker in self.ativos.items():
            if ticker == TICKER_PRINCIPAL:
                dados = self.coletar_ativo(nome, ticker)
                self.dados_coletados[nome] = dados
                return dados
        
        return pd.DataFrame()
    
    def salvar_dados(self, formato: str = 'csv'):
        """
        Salva os dados coletados em arquivos.
        
        Args:
            formato: Formato de salvamento ('csv' ou 'parquet')
        """
        if not self.dados_coletados:
            print("Nenhum dado para salvar.")
            return
        
        os.makedirs(DIRETORIO_DADOS, exist_ok=True)
        
        for nome, dados in self.dados_coletados.items():
            if formato == 'csv':
                caminho = os.path.join(DIRETORIO_DADOS, f'{nome.lower()}.csv')
                dados.to_csv(caminho)
            elif formato == 'parquet':
                caminho = os.path.join(DIRETORIO_DADOS, f'{nome.lower()}.parquet')
                dados.to_parquet(caminho)
            
            print(f"Dados de {nome} salvos em {caminho}")
    
    def carregar_dados(self, nome: str, formato: str = 'csv') -> pd.DataFrame:
        """
        Carrega dados previamente salvos.
        
        Args:
            nome: Nome do ativo
            formato: Formato do arquivo ('csv' ou 'parquet')
            
        Returns:
            DataFrame com dados do ativo
        """
        if formato == 'csv':
            caminho = os.path.join(DIRETORIO_DADOS, f'{nome.lower()}.csv')
            if os.path.exists(caminho):
                return pd.read_csv(caminho, index_col=0, parse_dates=True)
        elif formato == 'parquet':
            caminho = os.path.join(DIRETORIO_DADOS, f'{nome.lower()}.parquet')
            if os.path.exists(caminho):
                return pd.read_parquet(caminho)
        
        return pd.DataFrame()
    
    def obter_estatisticas_basicas(self) -> pd.DataFrame:
        """
        Calcula estatísticas básicas dos dados coletados.
        
        Returns:
            DataFrame com estatísticas de cada ativo
        """
        estatisticas = []
        
        for nome, dados in self.dados_coletados.items():
            if 'Fechamento' in dados.columns:
                retornos = dados['Fechamento'].pct_change().dropna()
                
                estatisticas.append({
                    'Ativo': nome,
                    'Inicio': dados.index.min().strftime('%Y-%m-%d'),
                    'Fim': dados.index.max().strftime('%Y-%m-%d'),
                    'Observacoes': len(dados),
                    'Preco_Inicial': dados['Fechamento'].iloc[0],
                    'Preco_Final': dados['Fechamento'].iloc[-1],
                    'Retorno_Total': (dados['Fechamento'].iloc[-1] / dados['Fechamento'].iloc[0] - 1) * 100,
                    'Media_Retorno_Diario': retornos.mean() * 100,
                    'Volatilidade_Diaria': retornos.std() * 100,
                    'Retorno_Minimo': retornos.min() * 100,
                    'Retorno_Maximo': retornos.max() * 100,
                    'Curtose': retornos.kurtosis(),
                    'Assimetria': retornos.skew()
                })
        
        return pd.DataFrame(estatisticas)


def gerar_dados_sinteticos_ibovespa():
    """
    Gera dados sintéticos do IBOVESPA caso a API não esteja disponível.
    Usa parâmetros calibrados com dados históricos reais.
    """
    np.random.seed(42)
    
    # Período
    datas = pd.date_range(start=DATA_INICIO, end=DATA_FIM, freq='B')
    n = len(datas)
    
    # Parâmetros calibrados do IBOVESPA
    mu_diario = 0.0005  # Retorno médio diário
    sigma_diario = 0.018  # Volatilidade diária (~28% anual)
    
    # Gerar retornos com distribuição t-Student (caudas pesadas)
    graus_liberdade = 4
    retornos = np.random.standard_t(graus_liberdade, n) * sigma_diario + mu_diario
    
    # Adicionar eventos extremos (crises)
    eventos_extremos = {
        '1999-01-13': -0.10,  # Desvalorização do Real
        '2008-10-06': -0.12,  # Crise Subprime
        '2008-10-15': -0.11,
        '2008-10-22': -0.10,
        '2017-05-18': -0.09,  # Joesley Day
        '2020-03-12': -0.14,  # COVID Circuit Breaker
        '2020-03-16': -0.13,
    }
    
    for data_str, retorno in eventos_extremos.items():
        try:
            idx = datas.get_loc(pd.Timestamp(data_str))
            retornos[idx] = retorno
        except:
            pass
    
    # Construir série de preços
    preco_inicial = 7000  # IBOVESPA em 1999
    precos = preco_inicial * np.exp(np.cumsum(retornos))
    
    # Criar DataFrame
    dados = pd.DataFrame({
        'Abertura': precos * (1 + np.random.normal(0, 0.002, n)),
        'Maxima': precos * (1 + np.abs(np.random.normal(0, 0.008, n))),
        'Minima': precos * (1 - np.abs(np.random.normal(0, 0.008, n))),
        'Fechamento': precos,
        'Volume': np.random.lognormal(20, 1, n),
        'Ativo': 'IBOVESPA',
        'Ticker': '^BVSP'
    }, index=datas)
    
    return dados


if __name__ == '__main__':
    # Teste do módulo
    coletor = ColetorDadosMercado()
    
    # Tentar coletar dados reais, senão usar sintéticos
    try:
        dados = coletor.coletar_ativo_principal()
        if dados.empty:
            print("\nUsando dados sintéticos calibrados...")
            dados = gerar_dados_sinteticos_ibovespa()
            coletor.dados_coletados['IBOVESPA'] = dados
    except Exception as e:
        print(f"\nErro na coleta: {e}")
        print("Usando dados sintéticos calibrados...")
        dados = gerar_dados_sinteticos_ibovespa()
        coletor.dados_coletados['IBOVESPA'] = dados
    
    # Salvar dados
    coletor.salvar_dados()
    
    # Exibir estatísticas
    print("\n" + "="*80)
    print("ESTATÍSTICAS BÁSICAS")
    print("="*80)
    estatisticas = coletor.obter_estatisticas_basicas()
    print(estatisticas.to_string(index=False))
