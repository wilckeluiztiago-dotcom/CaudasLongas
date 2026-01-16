# Modelo de Distribuições de Cauda Extra-Pesada para Risco de Mercado
# Autor: Luiz Tiago Wilcke
# Módulo: Pré-processamento de Dados

"""
Módulo para pré-processamento e preparação de dados financeiros.
Inclui cálculo de retornos, tratamento de outliers e normalização.
"""

import pandas as pd
import numpy as np
from scipy import stats
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configuracao.configuracao import (
    PRECISAO_DECIMAL, imprimir_separador, formatar_numero, AUTOR
)


class PreprocessadorDados:
    """
    Classe para pré-processamento de dados financeiros.
    
    Atributos:
        dados (pd.DataFrame): DataFrame com dados brutos
        retornos (pd.Series): Série de retornos calculados
    """
    
    def __init__(self, dados: pd.DataFrame):
        """
        Inicializa o preprocessador.
        
        Args:
            dados: DataFrame com dados de preços
        """
        self.dados_originais = dados.copy()
        self.dados = dados.copy()
        self.retornos = None
        self.retornos_log = None
        self.estatisticas = {}
        
    def calcular_retornos_simples(self, coluna: str = 'Fechamento') -> pd.Series:
        """
        Calcula retornos simples (aritméticos).
        
        Args:
            coluna: Nome da coluna com preços
            
        Returns:
            Série com retornos simples
        """
        if coluna not in self.dados.columns:
            raise ValueError(f"Coluna '{coluna}' não encontrada nos dados")
        
        self.retornos = self.dados[coluna].pct_change().dropna()
        self.retornos.name = 'Retorno_Simples'
        
        return self.retornos
    
    def calcular_retornos_logaritmicos(self, coluna: str = 'Fechamento') -> pd.Series:
        """
        Calcula retornos logarítmicos (log-returns).
        
        Args:
            coluna: Nome da coluna com preços
            
        Returns:
            Série com retornos logarítmicos
        """
        if coluna not in self.dados.columns:
            raise ValueError(f"Coluna '{coluna}' não encontrada nos dados")
        
        precos = self.dados[coluna]
        self.retornos_log = np.log(precos / precos.shift(1)).dropna()
        self.retornos_log.name = 'Retorno_Log'
        
        return self.retornos_log
    
    def tratar_dados_faltantes(self, metodo: str = 'interpolacao') -> pd.DataFrame:
        """
        Trata dados faltantes no DataFrame.
        
        Args:
            metodo: Método de tratamento ('interpolacao', 'ffill', 'bfill', 'remover')
            
        Returns:
            DataFrame com dados tratados
        """
        n_faltantes_antes = self.dados.isnull().sum().sum()
        
        if metodo == 'interpolacao':
            self.dados = self.dados.interpolate(method='time')
        elif metodo == 'ffill':
            self.dados = self.dados.fillna(method='ffill')
        elif metodo == 'bfill':
            self.dados = self.dados.fillna(method='bfill')
        elif metodo == 'remover':
            self.dados = self.dados.dropna()
        
        n_faltantes_depois = self.dados.isnull().sum().sum()
        
        print(f"Dados faltantes tratados: {n_faltantes_antes} -> {n_faltantes_depois}")
        
        return self.dados
    
    def remover_outliers_zscore(self, retornos: pd.Series = None, 
                                 limiar: float = 5.0) -> pd.Series:
        """
        Remove outliers usando z-score (para análise, não para dados originais).
        
        Args:
            retornos: Série de retornos
            limiar: Limite de z-score para considerar outlier
            
        Returns:
            Série sem outliers extremos
        """
        if retornos is None:
            retornos = self.retornos_log if self.retornos_log is not None else self.retornos
        
        if retornos is None:
            raise ValueError("Calcule os retornos primeiro")
        
        z_scores = np.abs(stats.zscore(retornos))
        mascara = z_scores < limiar
        
        n_removidos = len(retornos) - mascara.sum()
        print(f"Outliers identificados (z > {limiar}): {n_removidos}")
        
        return retornos[mascara]
    
    def identificar_valores_extremos(self, retornos: pd.Series = None,
                                     percentil_inferior: float = 1,
                                     percentil_superior: float = 99) -> pd.DataFrame:
        """
        Identifica valores extremos nos retornos.
        
        Args:
            retornos: Série de retornos
            percentil_inferior: Percentil inferior
            percentil_superior: Percentil superior
            
        Returns:
            DataFrame com valores extremos identificados
        """
        if retornos is None:
            retornos = self.retornos_log if self.retornos_log is not None else self.retornos
        
        limite_inferior = np.percentile(retornos, percentil_inferior)
        limite_superior = np.percentile(retornos, percentil_superior)
        
        extremos_negativos = retornos[retornos < limite_inferior]
        extremos_positivos = retornos[retornos > limite_superior]
        
        extremos = pd.DataFrame({
            'Data': list(extremos_negativos.index) + list(extremos_positivos.index),
            'Retorno': list(extremos_negativos.values) + list(extremos_positivos.values),
            'Tipo': ['Negativo'] * len(extremos_negativos) + ['Positivo'] * len(extremos_positivos)
        })
        
        extremos = extremos.sort_values('Retorno')
        
        return extremos
    
    def calcular_estatisticas_descritivas(self, retornos: pd.Series = None) -> dict:
        """
        Calcula estatísticas descritivas completas.
        
        Args:
            retornos: Série de retornos
            
        Returns:
            Dicionário com estatísticas
        """
        if retornos is None:
            retornos = self.retornos_log if self.retornos_log is not None else self.retornos
        
        if retornos is None:
            raise ValueError("Calcule os retornos primeiro")
        
        self.estatisticas = {
            'n_observacoes': len(retornos),
            'media': retornos.mean(),
            'mediana': retornos.median(),
            'desvio_padrao': retornos.std(),
            'variancia': retornos.var(),
            'minimo': retornos.min(),
            'maximo': retornos.max(),
            'amplitude': retornos.max() - retornos.min(),
            'assimetria': stats.skew(retornos),
            'curtose': stats.kurtosis(retornos),
            'curtose_excesso': stats.kurtosis(retornos, fisher=True),
            'percentil_1': np.percentile(retornos, 1),
            'percentil_5': np.percentile(retornos, 5),
            'percentil_10': np.percentile(retornos, 10),
            'percentil_25': np.percentile(retornos, 25),
            'percentil_75': np.percentile(retornos, 75),
            'percentil_90': np.percentile(retornos, 90),
            'percentil_95': np.percentile(retornos, 95),
            'percentil_99': np.percentile(retornos, 99),
            'iqr': np.percentile(retornos, 75) - np.percentile(retornos, 25),
            'volatilidade_anualizada': retornos.std() * np.sqrt(252),
            'retorno_anualizado': retornos.mean() * 252,
        }
        
        # Testes de normalidade
        if len(retornos) >= 20:
            jb_stat, jb_pvalue = stats.jarque_bera(retornos)
            self.estatisticas['jarque_bera_stat'] = jb_stat
            self.estatisticas['jarque_bera_pvalue'] = jb_pvalue
            
            if len(retornos) <= 5000:
                sw_stat, sw_pvalue = stats.shapiro(retornos[:5000])
                self.estatisticas['shapiro_wilk_stat'] = sw_stat
                self.estatisticas['shapiro_wilk_pvalue'] = sw_pvalue
        
        return self.estatisticas
    
    def normalizar_dados(self, retornos: pd.Series = None, 
                         metodo: str = 'zscore') -> pd.Series:
        """
        Normaliza os retornos.
        
        Args:
            retornos: Série de retornos
            metodo: Método de normalização ('zscore', 'minmax', 'robust')
            
        Returns:
            Série normalizada
        """
        if retornos is None:
            retornos = self.retornos_log if self.retornos_log is not None else self.retornos
        
        if metodo == 'zscore':
            normalizado = (retornos - retornos.mean()) / retornos.std()
        elif metodo == 'minmax':
            normalizado = (retornos - retornos.min()) / (retornos.max() - retornos.min())
        elif metodo == 'robust':
            mediana = retornos.median()
            iqr = np.percentile(retornos, 75) - np.percentile(retornos, 25)
            normalizado = (retornos - mediana) / iqr
        else:
            raise ValueError(f"Método '{metodo}' não suportado")
        
        return normalizado
    
    def calcular_retornos(self, coluna: str = 'Fechamento') -> pd.Series:
        """
        Método wrapper que calcula retornos logarítmicos.
        Chamado pelo main.py.
        
        Args:
            coluna: Coluna com preços
            
        Returns:
            Série de retornos
        """
        return self.calcular_retornos_logaritmicos(coluna)
    
    def estatisticas_descritivas(self, retornos: pd.Series = None) -> dict:
        """
        Método wrapper para calcular_estatisticas_descritivas.
        
        Args:
            retornos: Série de retornos
            
        Returns:
            Dicionário com estatísticas
        """
        return self.calcular_estatisticas_descritivas(retornos)
    
    def testes_normalidade(self, retornos: pd.Series = None) -> dict:
        """
        Realiza testes de normalidade.
        
        Args:
            retornos: Série de retornos
            
        Returns:
            Dicionário com resultados dos testes
        """
        if retornos is None:
            retornos = self.retornos_log if self.retornos_log is not None else self.retornos
        
        if retornos is None:
            raise ValueError("Calcule os retornos primeiro")
        
        resultados = {}
        
        # Jarque-Bera
        jb_stat, jb_pvalue = stats.jarque_bera(retornos)
        resultados['jarque_bera_stat'] = jb_stat
        resultados['jarque_bera_pvalue'] = jb_pvalue
        
        # Shapiro-Wilk (amostra limitada)
        n_amostra = min(5000, len(retornos))
        sw_stat, sw_pvalue = stats.shapiro(retornos[:n_amostra])
        resultados['shapiro_wilk_stat'] = sw_stat
        resultados['shapiro_wilk_pvalue'] = sw_pvalue
        
        # Anderson-Darling
        ad_result = stats.anderson(retornos, dist='norm')
        resultados['anderson_darling_stat'] = ad_result.statistic
        
        return resultados
    
    def obter_perdas(self, retornos: pd.Series = None) -> pd.Series:
        """
        Converte retornos em perdas (retornos negativos como positivos).
        Útil para análise de risco de cauda esquerda.
        
        Args:
            retornos: Série de retornos
            
        Returns:
            Série de perdas (valores positivos)
        """
        if retornos is None:
            retornos = self.retornos_log if self.retornos_log is not None else self.retornos
        
        perdas = -retornos
        perdas.name = 'Perdas'
        
        return perdas
    
    def criar_janela_movel(self, retornos: pd.Series = None,
                           janela: int = 252) -> pd.DataFrame:
        """
        Cria estatísticas de janela móvel.
        
        Args:
            retornos: Série de retornos
            janela: Tamanho da janela em dias
            
        Returns:
            DataFrame com estatísticas móveis
        """
        if retornos is None:
            retornos = self.retornos_log if self.retornos_log is not None else self.retornos
        
        janela_movel = pd.DataFrame({
            'Media_Movel': retornos.rolling(janela).mean(),
            'Volatilidade_Movel': retornos.rolling(janela).std(),
            'Assimetria_Movel': retornos.rolling(janela).skew(),
            'Curtose_Movel': retornos.rolling(janela).kurt(),
            'Min_Movel': retornos.rolling(janela).min(),
            'Max_Movel': retornos.rolling(janela).max(),
        })
        
        return janela_movel
    
    def imprimir_estatisticas(self):
        """Imprime as estatísticas descritivas de forma formatada."""
        if not self.estatisticas:
            print("Calcule as estatísticas primeiro.")
            return
        
        imprimir_separador("ESTATÍSTICAS DESCRITIVAS DOS RETORNOS")
        print(f"Autor: {AUTOR}\n")
        
        print("MEDIDAS DE TENDÊNCIA CENTRAL:")
        print(f"  Número de observações: {self.estatisticas['n_observacoes']}")
        print(f"  Média:                 {formatar_numero(self.estatisticas['media'])}")
        print(f"  Mediana:               {formatar_numero(self.estatisticas['mediana'])}")
        
        print("\nMEDIDAS DE DISPERSÃO:")
        print(f"  Desvio Padrão:         {formatar_numero(self.estatisticas['desvio_padrao'])}")
        print(f"  Variância:             {formatar_numero(self.estatisticas['variancia'])}")
        print(f"  Amplitude:             {formatar_numero(self.estatisticas['amplitude'])}")
        print(f"  IQR:                   {formatar_numero(self.estatisticas['iqr'])}")
        
        print("\nMEDIDAS DE FORMA:")
        print(f"  Assimetria:            {formatar_numero(self.estatisticas['assimetria'])}")
        print(f"  Curtose (excesso):     {formatar_numero(self.estatisticas['curtose_excesso'])}")
        
        print("\nMEDIDAS ANUALIZADAS:")
        print(f"  Volatilidade Anual:    {formatar_numero(self.estatisticas['volatilidade_anualizada'] * 100)}%")
        print(f"  Retorno Anual:         {formatar_numero(self.estatisticas['retorno_anualizado'] * 100)}%")
        
        print("\nPERCENTIS:")
        print(f"  1%:                    {formatar_numero(self.estatisticas['percentil_1'])}")
        print(f"  5%:                    {formatar_numero(self.estatisticas['percentil_5'])}")
        print(f"  95%:                   {formatar_numero(self.estatisticas['percentil_95'])}")
        print(f"  99%:                   {formatar_numero(self.estatisticas['percentil_99'])}")
        
        print("\nVALORES EXTREMOS:")
        print(f"  Mínimo:                {formatar_numero(self.estatisticas['minimo'])}")
        print(f"  Máximo:                {formatar_numero(self.estatisticas['maximo'])}")
        
        if 'jarque_bera_pvalue' in self.estatisticas:
            print("\nTESTES DE NORMALIDADE:")
            print(f"  Jarque-Bera p-valor:   {formatar_numero(self.estatisticas['jarque_bera_pvalue'])}")
            conclusao_jb = "Rejeita-se normalidade" if self.estatisticas['jarque_bera_pvalue'] < 0.05 else "Não rejeita normalidade"
            print(f"  Conclusão (α=5%):      {conclusao_jb}")


if __name__ == '__main__':
    # Teste do módulo
    from dados_mercado import ColetorDadosMercado, gerar_dados_sinteticos_ibovespa
    
    # Carregar ou gerar dados
    try:
        coletor = ColetorDadosMercado()
        dados = coletor.carregar_dados('IBOVESPA')
        if dados.empty:
            dados = gerar_dados_sinteticos_ibovespa()
    except:
        dados = gerar_dados_sinteticos_ibovespa()
    
    # Preprocessar
    preprocessador = PreprocessadorDados(dados)
    preprocessador.tratar_dados_faltantes()
    preprocessador.calcular_retornos_logaritmicos()
    preprocessador.calcular_estatisticas_descritivas()
    preprocessador.imprimir_estatisticas()
    
    # Identificar extremos
    print("\n" + "="*80)
    print("VALORES EXTREMOS (top 10)")
    print("="*80)
    extremos = preprocessador.identificar_valores_extremos()
    print(extremos.head(10).to_string(index=False))
