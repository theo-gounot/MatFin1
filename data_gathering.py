import marimo

__generated_with = "0.23.8"
app = marimo.App(layout_file="layouts/data_gathering.slides.json")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Matemática Financeira I

    ## Calibração de Modelos, Precificação de Opções e Monte Carlo

    Calibração via *jumps* (PETR4, VALE3, ABEV3) · Modelo Binomial vs. Black-Scholes · Método de Monte Carlo para opções exóticas

    ---

    **Arick Jurdan** — Engenharia / POLI–UFRJ

    *Apresentação interativa em Marimo (Reveal.js) — cada célula é executável ao vivo.*
    """)
    return


@app.cell
def _():
    import yfinance as yf
    import pandas as pd

    # 1. Baixa os dados
    PETR4 = yf.download("PETR4.SA", start="2023-08-31", end="2023-12-31")
    VALE = yf.download("VALE3.SA", start="2023-08-31", end="2023-12-31")
    AMBEV = yf.download("ABEV3.SA", start="2023-08-31", end="2023-12-31")

    # 2. CORREÇÃO: Remove o nível extra do ticker e transforma a Data em coluna normal
    PETR4.columns = PETR4.columns.droplevel(1)
    PETR4 = PETR4.reset_index()

    VALE.columns = VALE.columns.droplevel(1)
    VALE = VALE.reset_index()

    AMBEV.columns = AMBEV.columns.droplevel(1)
    AMBEV = AMBEV.reset_index()
    return AMBEV, PETR4, VALE, pd


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Item 1: Calibração do Modelo via Saltos (Jumps)

    Nesta seção, calibramos um modelo estocástico discreto para três ações do mercado brasileiro: **PETR4** (Petrobras), **VALE3** (Vale) e **ABEV3** (Ambev). Os dados foram coletados via `yfinance` no período de **1º de setembro a 31 de dezembro de 2023** (aproximadamente 4 meses), com frequência diária. A escolha desses ativos se deve à  pertencerem à setores distintos: petróleo, mineração e consumo.

    ### Definição dos Jumps

    Definimos o **jump** entre dois dias consecutivos como a razão entre o preço de abertura do dia seguinte e o preço de abertura do dia atual:

    $$J_t = \frac{S_{t+1}^{\text{Open}}}{S_t^{\text{Open}}}$$

    Essa escolha é natural porque, em modelos de precificação de ativos, o retorno relativo (e não o retorno absoluto) é o objeto de estudo. Se assumirmos que o logaritmo do preço segue um movimento browniano, então:

    $$\ln S_{t+1} - \ln S_t \sim \mathcal{N}\left(\mu - \frac{\sigma^2}{2}, \; \sigma^2\right)$$

    o que implica que a razão $S_{t+1}/S_t$ segue uma **distribuição log-normal**.

    ### Item 1A: Estatísticas dos Jumps

    Calculamos a média $m$ e o desvio-padrão $\sigma$ dos jumps para cada ativo. Como a série é diária, esses parâmetros estão na escala temporal de **um dia** ($\Delta t = 1$).

    **Observação:** O último dia da série temporal não possui um dia subsequente, portanto o jump correspondente recebe valor `NaN` e é desconsiderado .
    """)
    return


@app.cell
def _(AMBEV, PETR4, VALE):
    PETR4["Jumps"] = PETR4["Open"].shift(-1) / PETR4["Open"]
    VALE["Jumps"] = VALE["Open"].shift(-1) / VALE["Open"]
    AMBEV["Jumps"] = AMBEV["Open"].shift(-1) / AMBEV["Open"]
    return


@app.cell
def _(AMBEV, PETR4, VALE, pd):
    def pretty_description(X: pd.DataFrame,
                           name: str):
        print(f"Media dos jumps de {name}: {X['Jumps'].mean()}")
        print(f"Desvio padrao dos jumps de {name}: {X['Jumps'].std()}")

    pretty_description(PETR4, "PETR4")
    pretty_description(VALE, "VALE")
    pretty_description(AMBEV, "AMBEV")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Item 1B: Crescimento Médio e Aproximação Logarítmica

    Definimos a sequência de **crescimento médio** $t_i$ a partir do preço inicial $t_0 = s_0$ e da recorrência:

    $$t_{i+1} = m \cdot t_i$$

    onde $m$ é a média dos jumps calculada no Item 1A. Essa sequência representa a trajetória determinística que o ativo seguiria se, a cada dia, ocorresse exatamente o jump médio.

    Tomando o logaritmo, obtemos:

    $$\ln t_i = \ln s_0 + i \cdot \ln m$$

    Portanto, na escala logarítmica, $\ln t_i$ é uma **reta** com coeficiente angular $\ln m$. Isso permite visualizar diretamente o drift médio do ativo. Plotando $\ln s_i$ (série real) e $\ln t_i$ (crescimento médio) no mesmo gráfico, podemos observar como o preço real oscila em torno da tendência determinística.

    **Interpretação:** O coeficiente angular $\ln m$ mede a taxa média de crescimento contínuo do ativo. Se $m > 1$, o ativo tem tendência de alta; se $m < 1$, tendência de baixa.
    """)
    return


@app.cell
def _(pd):
    import matplotlib.pyplot as plt
    import numpy as np

    def B(df: pd.DataFrame, stock_name: str):
        T = [df['Open'].iloc[0]]
        m = df['Jumps'].mean()
    
        for i in range(1, len(df)):
            T.append(T[-1] * m)
    
        logT = np.log(T)
        logS = np.log(df['Open'])

        x_vals = np.arange(len(T))
    
        # O ajuste linear (polyfit) na escala logarítmica
        coefs = np.polyfit(x_vals, logT, 1)

        plt.figure(figsize=(8, 5))
        plt.plot(x_vals, logS, label=f"{stock_name} Original log($s_i$)", alpha=0.7) 
        plt.plot(x_vals, logT, label=f"Crescimento log($t_i$)", linewidth=2) 
    
        plt.title(f"Aproximação pelo Crescimento Médio: {stock_name}\nCoeficiente Angular $\\approx$ {coefs[0]:.6f}")
        plt.xlabel("Tempo (Dias)")
        plt.ylabel("Logaritmo do Preço")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()

    return B, np, plt


@app.cell
def _(AMBEV, B, PETR4, VALE):
    B(PETR4, "PETR4")
    B(VALE, "VALE")
    B(AMBEV, "AMBEV")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Item 1C: Simulação de Caminhos  Modelo Log-Normal

    Com base na média $m$ e no desvio-padrão $\sigma$ dos jumps, simulamos 5 caminhos possíveis para o preço do ativo ao longo do mesmo período da série temporal original (aproximadamente 4 meses).

    #### Justificativa do Modelo Log-Normal

    Temos à disposição apenas a média e o desvio-padrão dos jumps observados. Uma primeira tentativa seria modelar os jumps como normais:

    $$J_t \sim \mathcal{N}(m, \sigma^2)$$

    Porém, essa escolha permite valores negativos de $J_t$, o que é impossível.  Optamos, pelo **modelo log-normal**, no qual o logaritmo do jump segue uma distribuição normal:

    $$\ln J_t \sim \mathcal{N}\left(\ln m, \; \sigma^2\right)$$

    Isso garante $J_t > 0$ para todo $t$. A evolução do preço é dada por:

    $$S_{t+1} = S_t \cdot \exp\left(\ln m + \sigma Z\right), \qquad Z \sim \mathcal{N}(0,1)$$

    que é a discretização do modelo de Black-Scholes:

    $$S_{t+1} = S_t \exp\left(\left(\mu - \frac{\sigma^2}{2}\right)\Delta t + \sigma \sqrt{\Delta t} \, Z\right)$$

    > **Observação sobre viés:** O modelo log-normal possui um leve viés para a direita (valores maiores que a média são mais prováveis em escala absoluta), o que é consistente com a literatura financeira sobre "skewness" positiva dos retornos de curto prazo.
    """)
    return


@app.cell
def _(AMBEV, PETR4, VALE, np, plt):
    def simular_caminhos(S0, m, sigma, n_dias, n_caminhos=5):
        """Simula caminhos usando o modelo log-normal com drift m e volatilidade sigma."""
        caminhos = []
        rng = np.random.default_rng(42)
        for _ in range(n_caminhos):
            S = [S0]
            for _ in range(n_dias - 1):
                jump = np.exp(np.log(m) + sigma * rng.standard_normal())
                S.append(S[-1] * jump)
            caminhos.append(S)
        return np.array(caminhos)

    def plot_caminhos_simulados(df, nome, n_caminhos=5):
        S0 = df['Open'].iloc[0]
        m = df['Jumps'].mean()
        sigma = df['Jumps'].std()
        n_dias = len(df)
    
        caminhos = simular_caminhos(S0, m, sigma, n_dias, n_caminhos)
        x_vals = np.arange(n_dias)
    
        plt.figure(figsize=(10, 6))
        plt.plot(x_vals, df['Open'], label=f'{nome} Original', linewidth=2.5, color='black')
    
        cores = ['red', 'blue', 'green', 'orange', 'purple']
        for i, caminho in enumerate(caminhos):
            plt.plot(x_vals, caminho, label=f'Simulação {i+1}', alpha=0.7, color=cores[i])
    
        plt.title(f'Simulação de Caminhos - {nome}')
        plt.xlabel('Dias')
        plt.ylabel('Preço')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()

    plot_caminhos_simulados(PETR4, 'PETR4')
    plot_caminhos_simulados(VALE, 'VALE')
    plot_caminhos_simulados(AMBEV, 'AMBEV')
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Item 1D: Mudança de Escala Temporal ($\Delta t = 1/10$)

    Neste item, refinamos a discretização temporal: em vez de um passo por dia ($\Delta t = 1$), utilizamos **10 passos por dia** ($\Delta t = 1/10$). Isso permite uma representação mais suave da trajetória do ativo.

    No modelo log-normal, o logaritmo do jump acumulado sobre um intervalo $\Delta t$ possui média e variância proporcionais a $\Delta t$:

    $$\ln\left(\frac{S_{t+\Delta t}}{S_t}\right) \sim \mathcal{N}\left(\mu_{\text{novo}} \Delta t, \; \sigma_{\text{novo}}^2 \Delta t\right)$$

    Para recalibrar os parâmetros:
    - A média do log-jump escala linearmente: $\mu_{\text{novo}} = \ln(m) \cdot \Delta t$
    - O desvio-padrão escala com a raiz quadrada: $\sigma_{\text{novo}} = \sigma \cdot \sqrt{\Delta t}$

    Assim, o novo fator médio de crescimento por passo é:

    $$m_{\text{novo}} = \exp\left(\ln m \cdot \Delta t\right) = m^{\Delta t}$$

    Ao diminuir $\Delta t$, reduzimos o tamanho de cada salto, tornando a trajetória mais contínua. O número total de passos aumenta para $N_{\text{novo}} = N_{\text{dias}} / \Delta t$, mas o horizonte total permanece o mesmo.
    """)
    return


@app.cell
def _(AMBEV, PETR4, VALE, np, plt):
    def recalibrar_escala(df, dt_novo=1/10):
        """Recalibra o modelo para nova escala temporal."""
        m = df['Jumps'].mean()
        sigma = df['Jumps'].std()
    
        # No modelo log-normal: log(jump) ~ N(log(m), sigma^2)
        # Para dt_novo: log(jump) ~ N(log(m)*dt_novo, sigma^2 * dt_novo)
        mu_jump = np.log(m)
        mu_novo = mu_jump * dt_novo
        sigma_novo = sigma * np.sqrt(dt_novo)
    
        m_novo = np.exp(mu_novo)
        return m_novo, sigma_novo

    def simular_caminhos_escala(S0, m, sigma, n_dias, dt, n_caminhos=5):
        """Simula caminhos com escala temporal dt."""
        n_passos = int(n_dias / dt)
        caminhos = []
        rng = np.random.default_rng(42)
    
        for _ in range(n_caminhos):
            S = [S0]
            for _ in range(n_passos):
                jump = np.exp(np.log(m) + sigma * rng.standard_normal())
                S.append(S[-1] * jump)
            caminhos.append(S)
        return np.array(caminhos), n_passos

    def plot_comparacao_escalas(df, nome):
        S0 = df['Open'].iloc[0]
        m = df['Jumps'].mean()
        sigma = df['Jumps'].std()
        n_dias = len(df)
    
        # Recalibra para dt = 1/10
        m_novo, sigma_novo = recalibrar_escala(df, dt_novo=1/10)
    
        caminhos_novos, n_passos = simular_caminhos_escala(S0, m_novo, sigma_novo, n_dias, dt=1/10, n_caminhos=5)
    
        # Eixo temporal: original em dias, novo em passos
        x_original = np.arange(n_dias)
        x_novo = np.linspace(0, n_dias, n_passos + 1)
    
        plt.figure(figsize=(12, 6))
        plt.plot(x_original, df['Open'], label=f'{nome} Original', linewidth=2.5, color='black')
    
        cores = ['red', 'blue', 'green', 'orange', 'purple']
        for i, caminho in enumerate(caminhos_novos):
            plt.plot(x_novo, caminho, label=f'Simulação dt=1/10 {i+1}', alpha=0.6, color=cores[i])
    
        plt.title(f'Comparação de Escalas - {nome}\nOriginal (dt=1) vs Recalibrado (dt=1/10)')
        plt.xlabel('Dias')
        plt.ylabel('Preço')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()
    
        print(f"Original: m={m:.6f}, sigma={sigma:.6f}")
        print(f"Recalibrado (dt=1/10): m={m_novo:.6f}, sigma={sigma_novo:.6f}")

    plot_comparacao_escalas(PETR4, 'PETR4')
    plot_comparacao_escalas(VALE, 'VALE')
    plot_comparacao_escalas(AMBEV, 'AMBEV')
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Item 2: Comparação entre Modelo Binomial e Black-Scholes

    O objetivo desta seção é comparar a precificação de uma **call europeia** obtida pelo **modelo binomial** (abordagem discreta) com a fórmula fechada de **Black-Scholes** (abordagem contínua). Queremos verificar numericamente que o modelo binomial converge para Black-Scholes quando o número de passos $N \to \infty$ (ou seja, $\Delta t \to 0$).

    ### Escolha do Ativo, Strike e Vencimento

    Escolhemos a **PETR4** . O preço de exercício $K$ foi fixado próximo ao preço spot $S_0$ atual, evitando que a opção esteja profundamente "in the money" ou "out of the money", o que trivializaria o valor do contrato.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Item 2A: Implementação do Modelo Binomial para Call Europeu

    O **modelo binomial**  assume que, a cada passo $\Delta t$, o preço do ativo pode subir por um fator $u$ ou descer por um fator $d$:

    $$S_{t+\Delta t} = \begin{cases} S_t \cdot u & \text{com probabilidade } p \\ S_t \cdot d & \text{com probabilidade } 1-p \end{cases}$$

    Os fatores $u$ e $d$ são escolhidos de forma a replicar a volatilidade do ativo:

    $$u = e^{\sigma \sqrt{\Delta t}}, \qquad d = e^{-\sigma \sqrt{\Delta t}}$$

    A **probabilidade risco-neutra** $p$ é determinada pela condição de que o retorno esperado sob $p$ iguale a taxa livre de risco $r$:

    $$p = \frac{(1+r) - d}{u - d}$$

    O preço da call europeia é obtido por **indução reversa** na árvore binomial: a partir dos payoffs no vencimento $\max(S_T - K, 0)$, calculamos o valor esperado descontado em cada nó até a raiz.
    """)
    return


@app.cell
def _(PETR4, np):
    # Usando PETR4 como ativo
    # Preco atual (ultimo preço de fechamento disponível)
    S0_petr = PETR4['Close'].iloc[-1]
    print(f'Preço atual PETR4 (S0): {S0_petr:.2f}')
    K_petr = round(S0_petr, 2)
    # Escolhendo K e T apropriados
    # K próximo ao preço atual para nao trivializar
    T_dias = 40  # Strike proximo ao preço atual
    r_petr = 0.01  # dias
    m_petr = PETR4['Jumps'].mean()  # taxa livre de risco (1% ao dia, simplificado)
    sigma_petr = PETR4['Jumps'].std()
    # Parametros do modelo binomial baseados nos jumps da PETR4
    dt = 1
    u_petr = np.exp(sigma_petr * np.sqrt(dt))
    d_petr = np.exp(-sigma_petr * np.sqrt(dt))
    # Fator de subida e descida para o modelo binomial
    # u = exp(sigma * sqrt(dt)), d = exp(-sigma * sqrt(dt))
    print(f'Strike K = {K_petr}')  # 1 dia
    print(f'Periodos N = {T_dias}')
    print(f'u = {u_petr:.6f}')
    print(f'd = {d_petr:.6f}')

    def precificar_call_binomial(S0, K, u, d, r, N):
        """Precifica um Call Europeu via modelo binomial."""
        _p = (1 + r - d) / (u - d)
        q = 1 - _p
        S = np.zeros((N + 1, N + 1))
        for i in range(N + 1):
            for j in range(i + 1):
                S[i, j] = S0 * u ** j * d ** (i - j)
        V = np.zeros((N + 1, N + 1))
        for j in range(N + 1):  # Árvore de precos
            V[N, j] = max(S[N, j] - K, 0)
        for i in range(N - 1, -1, -1):
            for j in range(i + 1):
                V[i, j] = (_p * V[i + 1, j + 1] + q * V[i + 1, j]) / (1 + r)
        return (V[0, 0], S, V)
    preco_call_bin, S_arvore_petr, V_arvore_petr = precificar_call_binomial(S0_petr, K_petr, u_petr, d_petr, r_petr, T_dias)  # Valores no vencimento
    print(f'\nPreço do Call Europeu (Binomial): {preco_call_bin:.6f}')  # Inducao reversa
    return (
        K_petr,
        S0_petr,
        T_dias,
        precificar_call_binomial,
        r_petr,
        sigma_petr,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Item 2B: Convergência do Modelo Binomial ($\Delta t \to 0$)

    O **Teorema do Limite Central** garante que, quando o número de passos $N$ aumenta , a distribuição do preço terminal $S_T$ no modelo binomial converge para uma distribuição log-normal — exatamente a hipótese do modelo de Black-Scholes.

    Portanto, esperamos que o preço da call calculado pelo modelo binomial **converja** para o preço de Black-Scholes à medida que $N \to \infty$.

    Neste experimento, testamos $N \in \{10, 20, 40, 80, 160, 320, 640\}$. Para cada $N$:
    - Recalculamos $u = e^{\sigma \sqrt{\Delta t}}$ e $d = e^{-\sigma \sqrt{\Delta t}}$
    - Ajustamos a taxa de juros para a nova escala: $r_{\Delta t} = (1+r)^{\Delta t} - 1$
    - Precificamos a call pelo modelo binomial

    O gráfico do preço versus $N$ (escala log) deve mostrar uma estabilização, indicando convergência.
    """)
    return


@app.cell
def _(
    K_petr,
    S0_petr,
    T_dias,
    np,
    plt,
    precificar_call_binomial,
    r_petr,
    sigma_petr,
):
    def convergencia_binomial(S0, K, sigma, r, T, N_list):
        """Estuda convergencia do modelo binomial ao aumentar N (diminuir dt)."""
        precos = []
        for N in N_list:
            dt = T / N
            u = np.exp(sigma * np.sqrt(dt))
            d = np.exp(-sigma * np.sqrt(dt))
            r_dt = (1 + r) ** dt - 1  # Ajuste r para escala: r_dt = (1+r)^dt - 1
            preco, _, _ = precificar_call_binomial(S0, K, u, d, r_dt, N)
            precos.append(preco)
        return precos
    N_list = [10, 20, 40, 80, 160, 320, 640]
    precos_conv = convergencia_binomial(S0_petr, K_petr, sigma_petr, r_petr, T_dias, N_list)
    # Testando convergencia
    plt.figure(figsize=(10, 6))
    plt.plot(N_list, precos_conv, 'bo-', linewidth=2, markersize=8)
    plt.axhline(y=precos_conv[-1], color='r', linestyle='--', label=f'Convergência ≈ {precos_conv[-1]:.4f}')
    plt.title('Convergência do Modelo Binomial ao aumentar N ($\\Delta t \\to 0$)')
    plt.xlabel('N (número de passos)')
    plt.ylabel('Preço do Call')
    plt.xscale('log')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()
    for N, _p in zip(N_list, precos_conv):
        print(f'N={N:4d}: Preço = {_p:.6f}')
    return (precos_conv,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Item 2C: Comparação com a Fórmula de Black-Scholes

    A fórmula de **Black-Scholes** para o preço de uma call europeia é:

    $$C = S_0 \, \Phi(d_1) - K e^{-rT} \, \Phi(d_2)$$

    onde $\Phi(\cdot)$ é a função de distribuição acumulada da normal padrão, e:

    $$d_1 = \frac{\ln(S_0/K) + (r + \sigma^2/2)T}{\sigma \sqrt{T}}, \qquad d_2 = d_1 - \sigma \sqrt{T}$$

    Para aplicar a fórmula, convertemos os parâmetros diários para anuais (base 252 dias úteis):
    - Volatilidade anualizada: $\sigma_{\text{anual}} = \sigma_{\text{diária}} \cdot \sqrt{252}$
    - Taxa de juros anualizada: $r_{\text{anual}} = r_{\text{diária}} \cdot 252$
    - Tempo em anos: $T_{\text{anos}} = T_{\text{dias}} / 252$

    **Interpretação de $d_1$ e $d_2$:** O termo $d_1$ aparece na derivada parcial do preço da call em relação ao spot (delta da opção). O termo $d_2$ é o limiar de exercício em unidades de desvio-padrão. Quanto mais distante $d_2$ estiver de zero, mais provável (ou improvável) é o exercício da opção.
    """)
    return


@app.cell
def _(K_petr, S0_petr, T_dias, np, precos_conv, r_petr, sigma_petr):
    from scipy.stats import norm

    def black_scholes_call(S0, K, r, sigma, T):
        """Fórmula de Black-Scholes para Call Europeu."""
        d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        call = S0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
        return call, d1, d2

    # Usando os parametros anuais (converter taxa e volatilidade)
    # T em anos (40 dias = 40/252 anos aproximadamente)
    T_anos = T_dias / 252
    r_anual = r_petr * 252  # Convertendo taxa diaria para anual
    sigma_anual = sigma_petr * np.sqrt(252)  # Convertendo volatilidade diaria para anual

    print(f"Parâmetros Black-Scholes:")
    print(f"  S0 = {S0_petr:.2f}")
    print(f"  K = {K_petr:.2f}")
    print(f"  r (anual) = {r_anual:.4f}")
    print(f"  sigma (anual) = {sigma_anual:.4f}")
    print(f"  T (anos) = {T_anos:.4f}")

    preco_bs, d1, d2 = black_scholes_call(S0_petr, K_petr, r_anual, sigma_anual, T_anos)
    print(f"\nPreço Black-Scholes: {preco_bs:.6f}")
    print(f"Preço Binomial (N=640): {precos_conv[-1]:.6f}")
    print(f"Diferença: {abs(preco_bs - precos_conv[-1]):.6f}")
    print(f"d1 = {d1:.6f}, d2 = {d2:.6f}")
    print(f"N(d1) = {norm.cdf(d1):.6f}, N(d2) = {norm.cdf(d2):.6f}")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Item 3: Método de Monte Carlo para Contratos Não-Vanilla

    1. Simular um grande número $M$ de trajetórias do ativo sob a **medida risco-neutra**
    2. Calcular o payoff do contrato para cada trajetória
    3. Tirar a média dos payoffs e descontar pela taxa livre de risco:

    $$V = e^{-rT} \cdot \mathbb{E}^{\mathbb{Q}}\left[\text{payoff}(S_0, S_1, \dots, S_N)\right] \approx \frac{e^{-rT}}{M} \sum_{i=1}^{M} \text{payoff}^{(i)}$$

    ### Parâmetros do Experimento

    Utilizamos os seguintes parâmetros fixos:
    - $S_0 = 10$
    - $r = 1\%$ (taxa livre de risco por período)
    - $N = 40$ períodos (equivalente a 40 dias)
    - $u = 1.13$, $d = 0.85$ (fatores de subida e descida no modelo binomial)
    - $K = 45$ (strike do put asiático)

    A **probabilidade risco-neutra** no modelo binomial é:

    $$p = \frac{(1+r) - d}{u - d}$$

    ### Put Asiático Europeu

    O payoff do **put asiático europeu** depende da média  dos preços ao longo da trajetória:

    $$f(S_0, S_1, \dots, S_N) = \left(K - \frac{1}{N+1}\sum_{t=0}^{N} S_t\right)^{+}$$
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Item 3A: Monte Carlo com Diferentes Valores de $M$

    Para verificar a **convergência** do método de Monte Carlo, precisamos aumentar o número de simulações $M$ . A Lei dos Grandes Números garante que a média amostral converge para o valor esperado verdadeiro quando $M \to \infty$.

    Testamos $M \in \{200, 400, 800, 1600\}$. Para cada valor de $M$, repetimos a simulação **10 vezes** e calculamos:
    - A **média do preço estimado** entre as 10 repetições
    - O **desvio-padrão** dos preços entre repetições (mede a variabilidade do estimador)
    - O **erro padrão médio** do Monte Carlo: $\text{SE} = \frac{\sigma_{\text{payoffs}}}{\sqrt{M}}$

    O valor "exato" (referência) é tomado como o preço obtido com $M = 1600$, que é o maior número de simulações testado.
    """)
    return


@app.cell
def _(np):
    # Parametros do item 3
    S0_3 = 10.0
    r_3 = 0.01
    N_3 = 40
    u_3 = 1.13
    d_3 = 0.85
    K_3 = 45.0
    p_3 = (1 + r_3 - d_3) / (u_3 - d_3)
    # Probabilidade risco-neutra
    q_3 = 1 - p_3

    def simular_trajetoria(S0, u, d, N, p):
        """Simula uma trajetoria no modelo binomial."""
        S = [S0]
        for _ in range(N):
            if np.random.random() < _p:
                S.append(S[-1] * u)
            else:
                S.append(S[-1] * d)
        return S

    def monte_carlo_asian_put(S0, u, d, r, N, K, M):
        """Precifica Put Asiatico via Monte Carlo."""
        _p = (1 + r - d) / (u - d)
        payoffs = []
        for _ in range(M):
            S = simular_trajetoria(S0, u, d, N, _p)
            S_media = np.mean(S)
            payoffs.append(max(K - S_media, 0.0))
        preco = np.mean(payoffs) / (1 + r) ** N
        erro = np.std(payoffs) / np.sqrt(M) / (1 + r) ** N
        return (preco, erro)
    MAX_list = [200, 400, 800, 1600]
    n_repeticoes = 10
    resultados = {}
    for _MAX in MAX_list:
        precos = []
        erros = []
        for _ in range(n_repeticoes):
            _p, e = monte_carlo_asian_put(S0_3, u_3, d_3, r_3, N_3, K_3, _MAX)
            precos.append(_p)
            erros.append(e)
        resultados[_MAX] = {'media': np.mean(precos), 'std': np.std(precos), 'erro_medio': np.mean(erros)}
        print(f'MAX={_MAX:4d}: Média={np.mean(precos):.6f}, Desvio={np.std(precos):.6f}, Erro MC={np.mean(erros):.6f}')
    preco_exato = resultados[1600]['media']
    # Valor "exato" (aproximado com MAX=1600)
    print(f'\nValor exato (MAX=1600): {preco_exato:.6f}')
    return K_3, MAX_list, N_3, S0_3, d_3, preco_exato, r_3, resultados, u_3


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Item 3B: Gráfico do Erro em Escala Log-Log

    Para visualizar a convergência do método de Monte Carlo, plotamos o **erro absoluto** do preço estimado em função do número de simulações $M$, ambos em escala logarítmica.

    O erro absoluto é definido como:

    $$\text{Erro}(M) = \left| \hat{V}_M - V_{\text{exato}} \right|$$

    onde $\hat{V}_M$ é a média dos preços obtidos com $M$ simulações (média sobre as 10 repetições), e $V_{\text{exato}}$ é o preço de referência ($M = 1600$).
    """)
    return


@app.cell
def _(MAX_list, plt, preco_exato, resultados):
    # Calculando erro absoluto para cada MAX
    erros_abs = []
    for _MAX in MAX_list:
        erro = abs(resultados[_MAX]['media'] - preco_exato)
        erros_abs.append(erro)
    plt.figure(figsize=(10, 6))
    plt.loglog(MAX_list, erros_abs, 'bo-', linewidth=2, markersize=10)
    plt.title('Erro do Método Monte Carlo vs Número de Simulações (log-log)')
    plt.xlabel('MAX (número de simulações)')
    plt.ylabel('Erro absoluto')
    plt.grid(True, alpha=0.3, which='both')
    plt.show()
    print('Erros absolutos:')
    for _MAX, erro in zip(MAX_list, erros_abs):
        print(f'  MAX={_MAX:4d}: erro = {erro:.8f}')
    return (erros_abs,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Item 3C: Regressão Linear e Ordem de Convergência

    Para verificar quantitativamente a ordem de convergência do método de Monte Carlo, realizamos uma **regressão linear** na escala log-log. Supondo que o erro decresça como uma potência de $M$:

    $$\text{Erro}(M) \approx C \cdot M^{\beta}$$

    Tomando o logaritmo:

    $$\ln(\text{Erro}) = \ln C + \beta \cdot \ln M$$

    Ajustamos uma reta aos pontos $(\ln M, \ln(\text{Erro}))$ e extraímos o coeficiente angular $\beta$.

     **Resultado esperado:** A teoria do Monte Carlo prevê $\beta = -0,5$, pois o erro padrão do estimador é $O(1/\sqrt{M})$. Um valor experimental próximo de $-0,5$ confirma que nossa implementação está correta .

    Excluímos o ponto $M = 1600$ da regressão, pois ele é o valor de referência (erro zero por definição) e não carrega informação sobre a taxa de decaimento.
    """)
    return


@app.cell
def _(MAX_list, erros_abs, np, plt):
    # Regressão linear na escala log-log (excluindo MAX=1600 que é o valor de referência)
    MAX_reg = MAX_list[:-1]  # [200, 400, 800]
    erros_reg = erros_abs[:-1]  # exclui o erro zero

    log_MAX = np.log(MAX_reg)
    log_erro = np.log(erros_reg)

    # Ajuste linear: log(erro) = a + b * log(MAX)
    coefs = np.polyfit(log_MAX, log_erro, 1)
    a = coefs[1]
    b = coefs[0]

    print(f"Regressão linear: log(erro) = {a:.4f} + {b:.4f} * log(MAX)")
    print(f"Ordem de convergência (inclinação): {b:.4f}")
    print(f"Esperado teoricamente: -0.5 (erro ~ 1/sqrt(MAX))")

    # Plot com a reta de regressão
    plt.figure(figsize=(10, 6))
    plt.loglog(MAX_reg, erros_reg, 'bo-', linewidth=2, markersize=10, label='Erro observado')
    plt.loglog(MAX_reg, np.exp(a) * np.array(MAX_reg)**b, 'r--', linewidth=2, label=f'Ajuste linear (inclinação={b:.4f})')
    plt.title('Convergência do Monte Carlo - Regressão Linear (log-log)')
    plt.xlabel('MAX (número de simulações)')
    plt.ylabel('Erro absoluto')
    plt.legend()
    plt.grid(True, alpha=0.3, which='both')
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Item 3D: Put Asiático com Barreira (Down-and-Out)

    Uma **opção com barreira** é um contrato  cujo payoff depende não apenas do valor médio ou terminal do ativo, mas também de se o ativo **atingiu ou não** um determinado nível de preço (a barreira $B$) durante a vigência do contrato.

    No caso de uma **barreira down-and-out** (knock-out):
    - Se o preço do ativo **cair abaixo de $B$** em qualquer momento antes do vencimento, a opção é **cancelada** (payoff = 0).
    - Caso contrário, o payoff é o mesmo do put asiático sem barreira: $(K - S_{\text{média}})^{+}$.

    Formalmente:

    $$f(S_0, \dots, S_N) = \begin{cases} \left(K - \frac{1}{N+1}\sum_{t=0}^{N} S_t\right)^{+} & \text{se } S_t \geq B \; \forall t \\ 0 & \text{se } \exists t : S_t < B \end{cases}$$

    #### Escolha das Barreiras

    A escolha de $B$ deve levar em conta o comportamento esperado do ativo. Sob a medida risco-neutra, o valor esperado do ativo no vencimento é:

    $$\mathbb{E}^{\mathbb{Q}}[S_N] = S_0 (1+r)^N = 10 \cdot (1.01)^{40} \approx 14,89$$

    Como $K = 45$ é muito maior que o valor esperado, o put asiático sem barreira já tem valor substancial. Ao introduzir barreiras $B \in \{5, 6, 7, 8, 9\}$, investigamos como a probabilidade de "knock-out" afeta o preço do contrato.

    **Observação:** Barreiras muito baixas (ex: $B = 5$) são raramente atingidas, de modo que o preço do contrato com barreira se aproxima do preço sem barreira. À medida que $B$ aumenta, a probabilidade de knock-out cresce, reduzindo drasticamente o valor da opção. Esse efeito é esperado e ilustra o trade-off entre proteção e custo em opções estruturadas.
    """)
    return


@app.cell
def _(K_3, N_3, S0_3, d_3, np, preco_exato, r_3, u_3):
    def monte_carlo_asian_put_barrier(S0, u, d, r, N, K, B, M):
        """Precifica Put Asiatico com barreira down-and-out via Monte Carlo."""
        _p = (1 + r - d) / (u - d)
        payoffs = []
        for _ in range(M):
            S = [S0]
            ativado = True
            for _ in range(N):
                if np.random.random() < _p:
                    S.append(S[-1] * u)
                else:
                    S.append(S[-1] * d)
                if S[-1] < B:
                    ativado = False
                    break
            if ativado:
                S_media = np.mean(S)
                payoffs.append(max(K - S_media, 0.0))
            else:
                payoffs.append(0.0)
        preco = np.mean(payoffs) / (1 + r) ** N
        erro = np.std(payoffs) / np.sqrt(M) / (1 + r) ** N
        return (preco, erro)
    S_esperado = S0_3 * (1 + r_3) ** N_3
    print(f'Valor esperado de S_N em media neutra: {S_esperado:.4f}')
    print(f'Strike K: {K_3}')
    print(f'Preço put asiático (sem barreira): {preco_exato:.6f}')
    print()
    barreiras = [5.0, 6.0, 7.0, 8.0, 9.0]
    M_barrier = 1600
    for B_1 in barreiras:
        preco_bo, erro_bo = monte_carlo_asian_put_barrier(S0_3, u_3, d_3, r_3, N_3, K_3, B_1, M_barrier)
        reducao = (1 - preco_bo / preco_exato) * 100 if preco_exato > 0 else 0
        print(f'B={B_1:.1f}: Preço={preco_bo:.6f} ± {erro_bo:.6f}, Redução={reducao:.2f}%')
    return


if __name__ == "__main__":
    app.run()
