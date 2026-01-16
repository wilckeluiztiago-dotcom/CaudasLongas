# Modelo de Distribuições de Cauda Extra-Pesada para Risco de Mercado

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![Autor](https://img.shields.io/badge/Autor-Luiz%20Tiago%20Wilcke-green.svg)](#)
[![Licença](https://img.shields.io/badge/Licença-MIT-yellow.svg)](#licença)

## 📖 Descrição

Este projeto implementa um modelo estatístico avançado para análise de **risco de mercado** utilizando **distribuições de cauda extra-pesada** e **Teoria de Valores Extremos (EVT)**. O modelo é aplicado a dados do mercado financeiro brasileiro (IBOVESPA) no período de 1999 a 2024.

### Principais Características

- **Teoria de Valores Extremos (EVT)**:
  - Estimador de Hill para índice de cauda
  - Análise Peaks Over Threshold (POT)
  - Método Block Maxima com distribuição GEV

- **Distribuições de Cauda Pesada**:
  - Distribuição de Fréchet
  - Distribuição de Pareto Generalizada (GPD)

- **Métricas de Risco**:
  - Value at Risk (VaR) - 6 metodologias
  - Expected Shortfall (ES/CVaR)
  - Backtesting com testes de Kupiec, Christoffersen e Basel

- **Visualizações**:
  - Hill plots e Mean Residual Life plots
  - QQ-plots para diagnóstico de ajuste
  - Gráficos de backtesting e drawdown

## 📁 Estrutura do Projeto

```
NovoModelo/
├── configuracao/
│   └── configuracao.py          # Configurações globais
├── dados/
│   ├── dados_mercado.py         # Coleta de dados via Yahoo Finance
│   └── preprocessamento.py      # Preprocessamento e estatísticas
├── distribuicoes/
│   ├── distribuicao_frechet.py  # Distribuição de Fréchet
│   └── distribuicao_pareto.py   # Distribuição GPD
├── teoria_valores_extremos/
│   ├── hill_estimator.py        # Estimador de Hill
│   ├── peaks_over_threshold.py  # Análise POT
│   └── block_maxima.py          # Método Block Maxima
├── metricas_risco/
│   ├── var_calculator.py        # Cálculo de VaR
│   ├── expected_shortfall.py    # Expected Shortfall
│   └── backtesting.py           # Backtesting de VaR
├── visualizacao/
│   ├── graficos_distribuicao.py # Gráficos de distribuições
│   ├── graficos_risco.py        # Gráficos de risco
│   └── qq_plots.py              # QQ-plots
├── resultados/
│   └── graficos/                # Gráficos gerados
├── main.py                      # Script principal
└── README.md                    # Este arquivo
```

## 🚀 Instalação

### Requisitos

```bash
pip install numpy pandas scipy matplotlib yfinance
```

### Dependências

- Python 3.8+
- NumPy
- Pandas
- SciPy
- Matplotlib
- yfinance

## 📊 Uso

### Execução Completa

```bash
python main.py
```

O script irá:
1. Coletar dados do IBOVESPA (ou usar dados sintéticos calibrados)
2. Calcular retornos e estatísticas descritivas
3. Estimar índice de cauda via Hill estimator
4. Ajustar modelos POT e Block Maxima
5. Calcular VaR e ES usando múltiplas metodologias
6. Executar backtesting
7. Gerar visualizações
8. Produzir relatório final

### Uso Individual dos Módulos

```python
# Estimador de Hill
from teoria_valores_extremos.hill_estimator import EstimadorHill
hill = EstimadorHill(dados)
resultado = hill.selecionar_k_otimo()
print(f"Índice de cauda α = {resultado['alpha']:.4f}")

# Cálculo de VaR
from metricas_risco.var_calculator import CalculadorVaR
var = CalculadorVaR(retornos)
resultado = var.calcular_todos_vars(0.99)
print(f"VaR 99% (GPD) = {resultado['gpd']*100:.2f}%")

# Análise POT
from teoria_valores_extremos.peaks_over_threshold import AnalisePOT
pot = AnalisePOT(perdas)
pot.ajustar_gpd()
print(f"ξ = {pot.xi:.4f}, σ = {pot.sigma:.4f}")
```

## 📈 Metodologias de VaR

| Método | Descrição |
|--------|-----------|
| Histórico | Simulação histórica simples |
| Normal | VaR paramétrico assumindo normalidade |
| t-Student | VaR com distribuição t-Student |
| EWMA | Volatilidade exponencialmente ponderada |
| Cornish-Fisher | Expansão que corrige para assimetria e curtose |
| GPD | Teoria de Valores Extremos (Peaks Over Threshold) |

## 📊 Gráficos Gerados

- `histograma_distribuicao.png` - Histograma com ajustes
- `analise_caudas.png` - Análise log-log das caudas
- `hill_plot.png` - Hill plot para seleção de k
- `mrl_plot.png` - Mean Residual Life plot
- `serie_retornos.png` - Série temporal de retornos
- `volatilidade_retornos.png` - Volatilidade rolante
- `drawdown.png` - Análise de drawdown
- `var_backtesting.png` - Visualização do backtesting
- `qq_normal.png` - QQ-plot contra normal
- `qq_t_student.png` - QQ-plot contra t-Student
- `qq_gpd.png` - QQ-plot contra GPD
- `qq_comparacao.png` - Comparação de QQ-plots
- `diagnostico_caudas.png` - Diagnóstico de caudas

## 📐 Teoria de Valores Extremos

### Estimador de Hill

O estimador de Hill para o índice de cauda α é dado por:

$$\hat{\gamma} = \frac{1}{k} \sum_{i=1}^{k} \log\left(\frac{X_{(n-i+1)}}{X_{(n-k)}}\right)$$

onde $\hat{\alpha} = 1/\hat{\gamma}$.

### Distribuição de Pareto Generalizada (GPD)

$$G_{\xi,\sigma}(x) = 1 - \left(1 + \frac{\xi x}{\sigma}\right)^{-1/\xi}$$

- $\xi > 0$: Cauda pesada (tipo Fréchet)
- $\xi = 0$: Cauda exponencial
- $\xi < 0$: Cauda limitada (tipo Weibull)

### Distribuição de Valores Extremos Generalizados (GEV)

$$H_{\xi,\mu,\sigma}(x) = \exp\left\{-\left[1 + \xi\left(\frac{x-\mu}{\sigma}\right)\right]^{-1/\xi}\right\}$$

## 📋 Resultados Típicos

Para o IBOVESPA (1999-2024):

| Métrica | Valor |
|---------|-------|
| Observações | ~6.200 |
| Volatilidade Anual | ~25-30% |
| Índice de Cauda (α) | ~3-4 |
| VaR 99% (GPD) | ~4-5% |
| ES 99% (GPD) | ~6-7% |
| Razão ES/VaR | ~1.3-1.5 |

## 👤 Autor

**Luiz Tiago Wilcke**  
Estudante de Estatística - Unisociesc

## 📄 Licença

Este projeto está licenciado sob a Licença MIT.

## 📚 Referências

- Embrechts, P., Klüppelberg, C., & Mikosch, T. (1997). *Modelling Extremal Events*. Springer.
- McNeil, A. J., Frey, R., & Embrechts, P. (2015). *Quantitative Risk Management*. Princeton University Press.
- Coles, S. (2001). *An Introduction to Statistical Modeling of Extreme Values*. Springer.

---

*Desenvolvido para análise de risco de mercado com foco em eventos extremos.*
