# Modelo de Distribuições de Cauda Extra-Pesada para Risco de Mercado
# Autor: Luiz Tiago Wilcke
# Módulo: Estimador de Hill

"""
Módulo para estimação do índice de cauda usando o estimador de Hill.
Fundamental para caracterização de distribuições de cauda pesada.
"""

import numpy as np
import pandas as pd
from scipy import stats
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configuracao.configuracao import (
    PRECISAO_DECIMAL, formatar_numero, imprimir_separador, AUTOR,
    K_HILL_MIN, K_HILL_MAX
)


class EstimadorHill:
    """
    Implementação do Estimador de Hill para o índice de cauda.
    
    O índice de cauda α (alpha) determina o peso da cauda:
    - α < 2: Variância infinita
    - α < 1: Média infinita
    """
    
    def __init__(self, dados: np.ndarray):
        """
        Inicializa o estimador de Hill.
        
        Args:
            dados: Array de dados (serão usados valores positivos)
        """
        self.dados_originais = np.asarray(dados)
        # Usar valores absolutos e ordenar de forma decrescente
        self.dados = np.sort(np.abs(dados))[::-1]
        self.n = len(self.dados)
        self.estimativas_hill = None
        self.alpha_otimo = None
        self.k_otimo = None
        
    def calcular_hill(self, k: int) -> float:
        """
        Calcula o estimador de Hill para k observações extremas.
        
        Args:
            k: Número de estatísticas de ordem superiores a usar
            
        Returns:
            Estimativa do índice de cauda recíproco (1/α)
        """
        if k < 1 or k >= self.n:
            raise ValueError(f"k deve estar entre 1 e {self.n-1}")
        
        # Estatísticas de ordem extremas
        x_ordenado = self.dados[:k+1]
        
        # Estimador de Hill (média de log-razões)
        log_razoes = np.log(x_ordenado[:k]) - np.log(x_ordenado[k])
        gamma_hill = np.mean(log_razoes)
        
        return gamma_hill
    
    def calcular_alpha(self, k: int) -> float:
        """
        Calcula o índice de cauda α = 1/γ.
        
        Args:
            k: Número de estatísticas de ordem
            
        Returns:
            Estimativa do índice de cauda α
        """
        gamma = self.calcular_hill(k)
        
        if gamma > 0:
            return 1 / gamma
        else:
            return np.inf
    
    def hill_plot(self, k_min: int = None, k_max: int = None) -> pd.DataFrame:
        """
        Gera dados para o Hill plot (γ vs k).
        
        Args:
            k_min: k mínimo
            k_max: k máximo
            
        Returns:
            DataFrame com k e estimativas
        """
        if k_min is None:
            k_min = K_HILL_MIN
        if k_max is None:
            k_max = min(K_HILL_MAX, self.n - 1)
        
        ks = np.arange(k_min, k_max + 1)
        gammas = np.array([self.calcular_hill(k) for k in ks])
        alphas = np.where(gammas > 0, 1/gammas, np.inf)
        
        self.estimativas_hill = pd.DataFrame({
            'k': ks,
            'gamma_hill': gammas,
            'alpha': alphas,
            'fracao_amostra': ks / self.n
        })
        
        return self.estimativas_hill
    
    def selecionar_k_otimo(self, metodo: str = 'bootstrap') -> dict:
        """
        Seleciona o k ótimo usando diferentes métodos.
        
        Args:
            metodo: Método de seleção ('bootstrap', 'estabilidade', 'minimizar_amse')
            
        Returns:
            Dicionário com k ótimo e estimativas
        """
        if self.estimativas_hill is None:
            self.hill_plot()
        
        if metodo == 'estabilidade':
            # Método de estabilidade: menor variação local
            gammas = self.estimativas_hill['gamma_hill'].values
            ks = self.estimativas_hill['k'].values
            
            # Calcular variação móvel
            janela = 20
            variacoes = np.zeros(len(gammas) - janela)
            
            for i in range(len(gammas) - janela):
                variacoes[i] = np.std(gammas[i:i+janela])
            
            idx_otimo = np.argmin(variacoes) + janela // 2
            self.k_otimo = ks[idx_otimo]
            
        elif metodo == 'bootstrap':
            # Bootstrap para estimar erro padrão
            n_bootstrap = 200
            k_candidatos = self.estimativas_hill['k'].values[::10]  # Amostrar
            erros = []
            
            for k in k_candidatos:
                estimativas_boot = []
                for _ in range(n_bootstrap):
                    indices = np.random.choice(self.n, self.n, replace=True)
                    dados_boot = np.sort(np.abs(self.dados_originais[indices]))[::-1]
                    
                    if k < len(dados_boot):
                        log_razoes = np.log(dados_boot[:k]) - np.log(dados_boot[k])
                        estimativas_boot.append(np.mean(log_razoes))
                
                if len(estimativas_boot) > 0:
                    erros.append(np.std(estimativas_boot))
                else:
                    erros.append(np.inf)
            
            idx_otimo = np.argmin(erros)
            self.k_otimo = k_candidatos[idx_otimo]
            
        else:  # minimizar_amse
            # Regra do polegar
            self.k_otimo = int(np.sqrt(self.n))
        
        self.alpha_otimo = self.calcular_alpha(self.k_otimo)
        
        return {
            'k_otimo': self.k_otimo,
            'alpha': self.alpha_otimo,
            'gamma': 1/self.alpha_otimo if self.alpha_otimo > 0 else np.inf,
            'fracao_amostra': self.k_otimo / self.n,
            'metodo': metodo
        }
    
    def intervalo_confianca(self, k: int = None, nivel: float = 0.95) -> dict:
        """
        Calcula intervalo de confiança para o índice de cauda.
        
        Args:
            k: Número de observações extremas
            nivel: Nível de confiança
            
        Returns:
            Dicionário com intervalos
        """
        if k is None:
            k = self.k_otimo if self.k_otimo else int(np.sqrt(self.n))
        
        gamma = self.calcular_hill(k)
        
        # Erro padrão assintótico
        erro_padrao = gamma / np.sqrt(k)
        
        # Quantil normal
        z = stats.norm.ppf((1 + nivel) / 2)
        
        gamma_inf = gamma - z * erro_padrao
        gamma_sup = gamma + z * erro_padrao
        
        # Converter para alpha
        alpha = 1 / gamma if gamma > 0 else np.inf
        alpha_inf = 1 / gamma_sup if gamma_sup > 0 else np.inf
        alpha_sup = 1 / gamma_inf if gamma_inf > 0 else np.inf
        
        return {
            'gamma': gamma,
            'gamma_ic_inferior': gamma_inf,
            'gamma_ic_superior': gamma_sup,
            'alpha': alpha,
            'alpha_ic_inferior': alpha_inf,
            'alpha_ic_superior': alpha_sup,
            'erro_padrao': erro_padrao,
            'k': k,
            'nivel_confianca': nivel
        }
    
    def interpretar_resultado(self) -> str:
        """
        Interpreta o índice de cauda estimado.
        
        Returns:
            String com interpretação
        """
        if self.alpha_otimo is None:
            self.selecionar_k_otimo()
        
        alpha = self.alpha_otimo
        
        interpretacoes = []
        
        if alpha < 1:
            interpretacoes.append("• Cauda EXTREMAMENTE pesada")
            interpretacoes.append("• Média teórica INFINITA")
            interpretacoes.append("• Variância teórica INFINITA")
            interpretacoes.append("• ALTO risco de eventos extremos")
        elif alpha < 2:
            interpretacoes.append("• Cauda MUITO pesada (tipo Pareto)")
            interpretacoes.append("• Média finita, variância INFINITA")
            interpretacoes.append("• VaR pode subestimar perdas extremas")
        elif alpha < 3:
            interpretacoes.append("• Cauda PESADA")
            interpretacoes.append("• Média e variância finitas")
            interpretacoes.append("• Assimetria infinita ou imprecisa")
        elif alpha < 4:
            interpretacoes.append("• Cauda MODERADAMENTE pesada")
            interpretacoes.append("• Três primeiros momentos finitos")
        else:
            interpretacoes.append("• Cauda LEVE")
            interpretacoes.append("• Distribuição próxima da normal")
        
        return "\n".join(interpretacoes)
    
    def imprimir_resultados(self):
        """Imprime resultados da estimação de Hill."""
        imprimir_separador("ESTIMADOR DE HILL - ÍNDICE DE CAUDA")
        print(f"Autor: {AUTOR}\n")
        
        if self.estimativas_hill is None:
            self.hill_plot()
        
        if self.alpha_otimo is None:
            self.selecionar_k_otimo()
        
        print(f"Número de Observações: {self.n}")
        print(f"k ótimo selecionado: {self.k_otimo}")
        print(f"Fração da amostra: {formatar_numero(self.k_otimo/self.n)}\n")
        
        print("ESTIMATIVAS DO ÍNDICE DE CAUDA:")
        print(f"  γ (gamma) = 1/α:   {formatar_numero(1/self.alpha_otimo)}")
        print(f"  α (alpha):         {formatar_numero(self.alpha_otimo)}")
        
        # Intervalo de confiança
        ic = self.intervalo_confianca()
        print(f"\nINTERVALO DE CONFIANÇA (95%):")
        print(f"  α ∈ [{formatar_numero(ic['alpha_ic_inferior'])}, {formatar_numero(ic['alpha_ic_superior'])}]")
        print(f"  Erro padrão de γ: {formatar_numero(ic['erro_padrao'])}")
        
        print("\nINTERPRETAÇÃO:")
        print(self.interpretar_resultado())
        
        # Tabela resumo para diferentes k
        print("\nESTIMATIVAS PARA DIFERENTES k:")
        ks_exemplo = [10, 25, 50, 100, 200, 500]
        ks_validos = [k for k in ks_exemplo if k < self.n]
        
        for k in ks_validos:
            alpha = self.calcular_alpha(k)
            print(f"  k = {k:4d}: α = {formatar_numero(alpha)}")


class EstimadorMomentosHill:
    """
    Estimador de Momentos para o índice de cauda (alternativa ao Hill).
    """
    
    def __init__(self, dados: np.ndarray):
        """
        Inicializa o estimador de momentos.
        
        Args:
            dados: Array de dados
        """
        self.dados = np.sort(np.abs(dados))[::-1]
        self.n = len(self.dados)
        
    def calcular_momentos(self, k: int, r: int = 1) -> float:
        """
        Calcula momento r-ésimo de Hill.
        
        Args:
            k: Número de observações extremas
            r: Ordem do momento
            
        Returns:
            Momento de Hill de ordem r
        """
        x_ordenado = self.dados[:k+1]
        log_razoes = np.log(x_ordenado[:k]) - np.log(x_ordenado[k])
        
        momento = np.mean(log_razoes ** r)
        return momento
    
    def estimar_alpha(self, k: int) -> float:
        """
        Estima alpha usando razão de momentos.
        
        Args:
            k: Número de observações
            
        Returns:
            Estimativa de alpha
        """
        m1 = self.calcular_momentos(k, 1)
        m2 = self.calcular_momentos(k, 2)
        
        # Razão de momentos
        rho = 1 - m1**2 / m2
        
        if m1 > 0:
            return 1 / m1
        else:
            return np.inf


if __name__ == '__main__':
    # Teste do módulo
    np.random.seed(42)
    
    # Gerar dados de Pareto (cauda pesada conhecida)
    alpha_verdadeiro = 2.5
    dados = (np.random.pareto(alpha_verdadeiro, 5000) + 1)
    
    # Estimar
    hill = EstimadorHill(dados)
    hill.imprimir_resultados()
    
    print(f"\n{'='*80}")
    print("COMPARAÇÃO COM VALOR VERDADEIRO")
    print('='*80)
    print(f"  α verdadeiro:  {alpha_verdadeiro:.5f}")
    print(f"  α estimado:    {hill.alpha_otimo:.5f}")
    print(f"  Erro relativo: {abs(hill.alpha_otimo - alpha_verdadeiro)/alpha_verdadeiro*100:.2f}%")
