# Modelo de Distribuições de Cauda Extra-Pesada para Risco de Mercado
# Autor: Luiz Tiago Wilcke
# Módulo: Configurações Globais

"""
Módulo de configurações globais para o modelo de risco de mercado
com distribuições de cauda extra-pesada.
"""

import os
from datetime import datetime

# =============================================================================
# CONFIGURAÇÕES DE DIRETÓRIOS
# =============================================================================

DIRETORIO_BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIRETORIO_DADOS = os.path.join(DIRETORIO_BASE, 'dados')
DIRETORIO_RESULTADOS = os.path.join(DIRETORIO_BASE, 'resultados')
DIRETORIO_GRAFICOS = os.path.join(DIRETORIO_RESULTADOS, 'graficos')

# Criar diretórios se não existirem
for diretorio in [DIRETORIO_DADOS, DIRETORIO_RESULTADOS, DIRETORIO_GRAFICOS]:
    os.makedirs(diretorio, exist_ok=True)

# =============================================================================
# CONFIGURAÇÕES TEMPORAIS
# =============================================================================

DATA_INICIO = '1999-01-01'
DATA_FIM = '2024-12-31'
FREQUENCIA = 'D'  # Diária

# =============================================================================
# ATIVOS DO MERCADO BRASILEIRO
# =============================================================================

ATIVOS = {
    'IBOVESPA': '^BVSP',
    'DOLAR': 'USDBRL=X',
    'PETROBRAS': 'PETR4.SA',
    'VALE': 'VALE3.SA',
    'ITAU': 'ITUB4.SA',
    'BRADESCO': 'BBDC4.SA',
    'BANCO_BRASIL': 'BBAS3.SA',
    'AMBEV': 'ABEV3.SA',
}

# Ativo principal para análise
ATIVO_PRINCIPAL = 'IBOVESPA'
TICKER_PRINCIPAL = ATIVOS[ATIVO_PRINCIPAL]

# =============================================================================
# CONFIGURAÇÕES DE RISCO
# =============================================================================

# Níveis de confiança para VaR
NIVEIS_CONFIANCA = [0.90, 0.95, 0.99, 0.995, 0.999]

# Janela de estimação (dias úteis)
JANELA_ESTIMACAO = 252  # 1 ano

# Janela de backtesting
JANELA_BACKTESTING = 250

# Horizonte de risco (dias)
HORIZONTE_RISCO = 1

# =============================================================================
# PARÂMETROS DE TEORIA DE VALORES EXTREMOS
# =============================================================================

# Percentil inicial para threshold
PERCENTIL_THRESHOLD_INICIAL = 0.90

# Número de observações para estimador de Hill
K_HILL_MIN = 10
K_HILL_MAX = 500

# =============================================================================
# CONFIGURAÇÕES DE VISUALIZAÇÃO
# =============================================================================

# Cores para gráficos
CORES = {
    'primaria': '#1f77b4',
    'secundaria': '#ff7f0e',
    'terciaria': '#2ca02c',
    'quaternaria': '#d62728',
    'quintenaria': '#9467bd',
    'sextupla': '#8c564b',
    'setima': '#e377c2',
    'oitava': '#7f7f7f',
}

# Tamanho padrão de figuras
TAMANHO_FIGURA = (12, 8)
TAMANHO_FIGURA_PEQUENA = (10, 6)
TAMANHO_FIGURA_GRANDE = (16, 10)

# DPI para salvamento
DPI_GRAFICOS = 150

# Estilo de gráficos
ESTILO_GRAFICO = 'seaborn-v0_8-whitegrid'

# =============================================================================
# CONFIGURAÇÕES NUMÉRICAS
# =============================================================================

# Precisão para exibição
PRECISAO_DECIMAL = 5

# Semente para reprodutibilidade
SEMENTE_ALEATORIA = 42

# Número de simulações Monte Carlo
N_SIMULACOES = 10000

# =============================================================================
# CENÁRIOS DE ESTRESSE HISTÓRICOS BRASILEIROS
# =============================================================================

CENARIOS_ESTRESSE = {
    'Crise_Asiatica_1997': {'inicio': '1997-10-01', 'fim': '1997-11-30'},
    'Crise_Russia_1998': {'inicio': '1998-08-01', 'fim': '1998-10-31'},
    'Desvalorizacao_Real_1999': {'inicio': '1999-01-01', 'fim': '1999-03-31'},
    'Crise_Argentina_2001': {'inicio': '2001-10-01', 'fim': '2002-03-31'},
    'Eleicao_Lula_2002': {'inicio': '2002-05-01', 'fim': '2002-10-31'},
    'Crise_Subprime_2008': {'inicio': '2008-09-01', 'fim': '2009-03-31'},
    'Crise_Europa_2011': {'inicio': '2011-08-01', 'fim': '2011-12-31'},
    'Impeachment_2015_2016': {'inicio': '2015-08-01', 'fim': '2016-05-31'},
    'Joesley_Day_2017': {'inicio': '2017-05-15', 'fim': '2017-06-15'},
    'COVID_2020': {'inicio': '2020-02-15', 'fim': '2020-05-31'},
    'Crise_Fiscal_2021': {'inicio': '2021-09-01', 'fim': '2021-12-31'},
}

# =============================================================================
# METADADOS DO PROJETO
# =============================================================================

AUTOR = 'Luiz Tiago Wilcke'
VERSAO = '1.0.0'
DATA_CRIACAO = datetime.now().strftime('%Y-%m-%d')
DESCRICAO = 'Modelo estatístico de distribuições de cauda extra-pesada para análise de risco de mercado financeiro brasileiro'

# =============================================================================
# FUNÇÕES AUXILIARES DE CONFIGURAÇÃO
# =============================================================================

def obter_caminho_grafico(nome_arquivo: str) -> str:
    """Retorna o caminho completo para salvar um gráfico."""
    return os.path.join(DIRETORIO_GRAFICOS, nome_arquivo)

def obter_caminho_dados(nome_arquivo: str) -> str:
    """Retorna o caminho completo para um arquivo de dados."""
    return os.path.join(DIRETORIO_DADOS, nome_arquivo)

def formatar_numero(valor: float, precisao: int = PRECISAO_DECIMAL) -> str:
    """Formata um número com a precisão especificada."""
    return f'{valor:.{precisao}f}'

def imprimir_separador(titulo: str = '', caractere: str = '=', largura: int = 80):
    """Imprime um separador visual no console."""
    if titulo:
        espacos = (largura - len(titulo) - 2) // 2
        print(f"\n{caractere * espacos} {titulo} {caractere * espacos}")
    else:
        print(caractere * largura)

if __name__ == '__main__':
    print(f"Configurações do Modelo - {DESCRICAO}")
    print(f"Autor: {AUTOR}")
    print(f"Versão: {VERSAO}")
    print(f"Período: {DATA_INICIO} a {DATA_FIM}")
    print(f"Ativo Principal: {ATIVO_PRINCIPAL} ({TICKER_PRINCIPAL})")
