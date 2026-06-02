import marimo

__generated_with = "0.23.8"
app = marimo.App(width="medium", layout_file="layouts/apresentacao.slides.json")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import yfinance as yf
    import matplotlib.pyplot as plt
    from scipy.stats import norm

    def precificar_call_binomial(S0, K, u, d, r, N):
        """Precifica um Call Europeu via modelo binomial (indução reversa na árvore)."""
        p = ((1 + r) - d) / (u - d)
        q = 1 - p
        S = np.zeros((N + 1, N + 1))
        for i in range(N + 1):
            for j in range(i + 1):
                S[i, j] = S0 * (u ** j) * (d ** (i - j))
        V = np.zeros((N + 1, N + 1))
        for j in range(N + 1):
            V[N, j] = max(S[N, j] - K, 0)
        for i in range(N - 1, -1, -1):
            for j in range(i + 1):
                V[i, j] = (p * V[i + 1, j + 1] + q * V[i + 1, j]) / (1 + r)
        return V[0, 0], S, V

    mo.md(
        r"""
        # Matemática Financeira
        ## Calibração log-normal · Modelo Binomial × Black–Scholes · Monte Carlo

        ---

        **Roteiro**

        1. **Calibração via saltos (*jumps*)** — estimação de $m$ e $\sigma$, crescimento
           médio e simulação de caminhos (modelo log-normal / Black–Scholes discreto).
        2. **Binomial × Black–Scholes** — precificação de uma *call* europeia e a
           convergência do modelo binomial quando $N \to \infty$.
        3. **Monte Carlo** — *put* asiática (com e sem barreira *down-and-out*) e a ordem
           de convergência $O(1/\sqrt{M})$.

        *Ativos: **PETR4**, **VALE3** e **MGLU3** — dados diários de set/2023 a dez/2023 (via `yfinance`).*
        """
    )
    return mo, norm, np, plt, precificar_call_binomial, yf


@app.cell
def _(mo, yf):
    PETR4 = yf.download("PETR4.SA", start="2023-08-31", end="2023-12-31")
    VALE = yf.download("VALE3.SA", start="2023-08-31", end="2023-12-31")
    MGLU3 = yf.download("MGLU3.SA", start="2023-08-31", end="2023-12-31")

    # Remove o nível extra do ticker nas colunas
    for _df in (PETR4, VALE, MGLU3):
        _df.columns = _df.columns.droplevel(1)

    PETR4 = PETR4.reset_index()
    VALE = VALE.reset_index()
    MGLU3 = MGLU3.reset_index()

    # Jump = razão entre aberturas consecutivas
    PETR4["Jumps"] = PETR4["Open"].shift(-1) / PETR4["Open"]
    VALE["Jumps"] = VALE["Open"].shift(-1) / VALE["Open"]
    MGLU3["Jumps"] = MGLU3["Open"].shift(-1) / MGLU3["Open"]

    mo.md(
        r"""
        ## 1 · Calibração do Modelo via Saltos (*Jumps*)

        Calibramos um modelo estocástico discreto para três ações brasileiras:
        **PETR4** (Petrobras), **VALE3** (Vale) e **MGLU3** (Magazine Luiza). Dados coletados
        via `yfinance` no período de **1º de setembro a 31 de dezembro de 2023** (≈ 4 meses),
        com frequência diária.

        ### Definição dos *jumps*

        Definimos o **jump** entre dois dias consecutivos como a razão entre o preço de
        abertura do dia seguinte e o do dia atual:

        $$J_t = \frac{S_{t+1}^{\text{Open}}}{S_t^{\text{Open}}}$$

        A escolha é natural: em precificação de ativos, o objeto de estudo é o **retorno
        relativo** (não o absoluto). Se o logaritmo do preço segue um movimento browniano,

        $$\ln S_{t+1} - \ln S_t \sim \mathcal{N}\!\left(\mu - \frac{\sigma^2}{2}, \; \sigma^2\right),$$

        o que implica que a razão $S_{t+1}/S_t$ segue uma **distribuição log-normal**.
        """
    )
    return MGLU3, PETR4, VALE


@app.cell
def _(MGLU3, PETR4, VALE, mo):
    _stats = [
        ("PETR4", PETR4["Jumps"].mean(), PETR4["Jumps"].std()),
        ("VALE3", VALE["Jumps"].mean(), VALE["Jumps"].std()),
        ("MGLU3", MGLU3["Jumps"].mean(), MGLU3["Jumps"].std()),
    ]
    _tabela = "| Ativo | Média $m$ | Desvio-padrão $\\sigma$ |\n|:--|--:|--:|\n" + "\n".join(
        f"| {nome} | {m:.6f} | {s:.6f} |" for nome, m, s in _stats
    )
    mo.vstack(
        [
            mo.md(
                r"""
                ## 1A · Estatísticas dos *jumps*

                Calculamos a média $m$ e o desvio-padrão $\sigma$ dos *jumps* de cada ativo.
                Como a série é diária, esses parâmetros estão na escala temporal de
                **um dia** ($\Delta t = 1$).

                **Observação:** o último dia da série não possui dia subsequente, portanto o
                *jump* correspondente recebe `NaN` e é descartado.
                """
            ),
            mo.md(_tabela),
        ]
    )
    return


@app.cell
def _(MGLU3, PETR4, VALE, mo, np, plt):
    def _plot_crescimento(df, stock_name, ax):
        # Série aproximada pelo crescimento médio: t_{i+1} = m * t_i
        T = [df["Open"].iloc[0]]
        m = df["Jumps"].mean()
        for _i in range(1, len(df)):
            T.append(T[-1] * m)

        logT = np.log(T)
        logS = np.log(df["Open"])
        x_vals = np.arange(len(T))

        coefs = np.polyfit(x_vals, logT, 1)
        coef_angular = np.ravel(coefs)[0]

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_linewidth(1.4)
        ax.spines["bottom"].set_linewidth(1.4)
        ax.plot(x_vals, logS, linewidth=2.8, alpha=0.9, label=f"{stock_name} Original")
        ax.plot(
            x_vals,
            logT,
            linewidth=3,
            linestyle="--",
            label=rf"Crescimento Médio | $\alpha \approx {coef_angular:.6f}$",
        )
        ax.set_title(stock_name, fontsize=22, fontweight="bold", pad=12)
        ax.set_xlabel("Dias", fontsize=18, labelpad=10)
        ax.set_ylabel("Log do Preço", fontsize=18, labelpad=10)
        ax.legend(
            frameon=True,
            facecolor="white",
            edgecolor="lightgray",
            framealpha=0.95,
            fancybox=True,
            shadow=False,
            fontsize=16,
            loc="best",
        )
        ax.grid(False)
        ax.tick_params(axis="both", labelsize=12, width=1.2)

    _fig, _axes = plt.subplots(1, 3, figsize=(22, 7), sharey=False)
    _plot_crescimento(PETR4, "PETR4", _axes[0])
    _plot_crescimento(VALE, "VALE3", _axes[1])
    _plot_crescimento(MGLU3, "MGLU3", _axes[2])
    _fig.tight_layout()

    mo.vstack(
        [
            mo.md(
                r"""
                ## 1B · Crescimento Médio e Aproximação Logarítmica

                Definimos a sequência de **crescimento médio** a partir de $t_0 = s_0$ e da
                recorrência $t_{i+1} = m \cdot t_i$, onde $m$ é a média dos *jumps* (Item 1A).
                Ela representa a trajetória determinística que o ativo seguiria se, a cada dia,
                ocorresse exatamente o *jump* médio. Tomando o logaritmo:

                $$\ln t_i = \ln s_0 + i \cdot \ln m,$$

                ou seja, na escala logarítmica $\ln t_i$ é uma **reta** de coeficiente angular
                $\ln m$. Plotando $\ln s_i$ (série real) e $\ln t_i$ (crescimento médio) no
                mesmo gráfico, observamos o preço real oscilando em torno da tendência.
                """
            ),
            mo.as_html(_fig),
        ]
    )
    return


@app.cell
def _(MGLU3, PETR4, VALE, mo, np, plt):
    # `simular_caminhos` não estava definida no notebook original (vinha de outro arquivo).
    # Reconstruída aqui a partir do modelo log-normal descrito neste slide:
    #   S_{t+1} = S_t * exp(ln m + sigma * Z),  Z ~ N(0, 1)
    def _simular_caminhos(S0, m, sigma, n_dias, n_caminhos=5):
        caminhos = []
        rng = np.random.default_rng()
        for _ in range(n_caminhos):
            S = [S0]
            for _ in range(n_dias - 1):
                jump = np.exp(np.log(m) + sigma * rng.standard_normal())
                S.append(S[-1] * jump)
            caminhos.append(S)
        return np.array(caminhos)

    def _plot_caminhos_simulados(df, nome, ax, n_caminhos=5):
        S0 = df["Open"].iloc[0]
        m = df["Jumps"].mean()
        sigma = df["Jumps"].std()
        n_dias = len(df)

        caminhos = _simular_caminhos(S0, m, sigma, n_dias, n_caminhos)
        x_vals = np.arange(n_dias)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_linewidth(1.4)
        ax.spines["bottom"].set_linewidth(1.4)
        ax.plot(x_vals, df["Open"], linewidth=3, color="black", alpha=0.95, label=f"{nome} Original")

        cores = ["royalblue", "tomato", "seagreen", "darkorange", "purple"]
        for i, caminho in enumerate(caminhos):
            ax.plot(
                x_vals,
                caminho,
                linewidth=2.2,
                alpha=0.75,
                color=cores[i % len(cores)],
                label=f"Simulação {i + 1}",
            )

        ax.set_title(nome, fontsize=22, fontweight="bold", pad=12)
        ax.set_xlabel("Dias", fontsize=18, labelpad=10)
        ax.set_ylabel("Preço", fontsize=18, labelpad=10)
        ax.legend(
            frameon=True,
            facecolor="white",
            edgecolor="lightgray",
            framealpha=0.95,
            fancybox=True,
            shadow=False,
            fontsize=15,
            loc="best",
        )
        ax.grid(False)
        ax.tick_params(axis="both", labelsize=12, width=1.2)

    _fig, _axes = plt.subplots(1, 3, figsize=(24, 7), sharey=False)
    _plot_caminhos_simulados(PETR4, "PETR4", _axes[0])
    _plot_caminhos_simulados(VALE, "VALE3", _axes[1])
    _plot_caminhos_simulados(MGLU3, "MGLU3", _axes[2])
    _fig.tight_layout()

    mo.vstack(
        [
            mo.md(
                r"""
                ## 1C · Simulação de Caminhos — Modelo Log-Normal

                Com a média $m$ e o desvio-padrão $\sigma$ dos *jumps*, simulamos 5 caminhos
                possíveis ao longo do mesmo período da série original.

                Modelar os *jumps* como normais, $J_t \sim \mathcal{N}(m, \sigma^2)$,
                permitiria valores negativos — impossível para um preço. Optamos pelo
                **modelo log-normal**, em que o logaritmo do *jump* é normal:

                $$\ln J_t \sim \mathcal{N}\!\left(\ln m, \; \sigma^2\right) \;\Rightarrow\; J_t > 0 .$$

                A evolução do preço é $S_{t+1} = S_t \cdot \exp(\ln m + \sigma Z)$, com
                $Z \sim \mathcal{N}(0,1)$ — a discretização de Black–Scholes:

                $$S_{t+1} = S_t \exp\!\left(\left(\mu - \tfrac{\sigma^2}{2}\right)\Delta t + \sigma \sqrt{\Delta t}\, Z\right).$$
                """
            ),
            mo.as_html(_fig),
        ]
    )
    return


@app.cell
def _(MGLU3, PETR4, VALE, mo, np, plt):
    def _recalibrar_escala(df, dt_novo=1 / 10):
        """Recalibra o modelo log-normal para uma nova escala temporal."""
        m = df["Jumps"].mean()
        sigma = df["Jumps"].std()
        mu_novo = np.log(m) * dt_novo
        sigma_novo = sigma * np.sqrt(dt_novo)
        m_novo = np.exp(mu_novo)
        return m_novo, sigma_novo

    def _simular_caminhos_escala(S0, m, sigma, n_dias, dt, n_caminhos=5):
        n_passos = int(n_dias / dt)
        caminhos = []
        rng = np.random.default_rng()
        for _ in range(n_caminhos):
            S = [S0]
            for _ in range(n_passos):
                jump = np.exp(np.log(m) + sigma * rng.standard_normal())
                S.append(S[-1] * jump)
            caminhos.append(S)
        return np.array(caminhos), n_passos

    def _plot_comparacao_escalas(df, nome, ax, n_caminhos=5):
        S0 = df["Open"].iloc[0]
        m = df["Jumps"].mean()
        sigma = df["Jumps"].std()
        n_dias = len(df)

        m_novo, sigma_novo = _recalibrar_escala(df, dt_novo=1 / 10)
        caminhos_novos, n_passos = _simular_caminhos_escala(
            S0, m_novo, sigma_novo, n_dias, dt=1 / 10, n_caminhos=n_caminhos
        )

        x_original = np.arange(n_dias)
        x_novo = np.linspace(0, n_dias, n_passos + 1)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_linewidth(1.4)
        ax.spines["bottom"].set_linewidth(1.4)
        ax.plot(x_original, df["Open"], linewidth=3, color="black", alpha=0.95, label=f"{nome} Original")

        cores = ["royalblue", "tomato", "seagreen", "darkorange", "purple"]
        for i, caminho in enumerate(caminhos_novos):
            ax.plot(
                x_novo,
                caminho,
                linewidth=2.2,
                alpha=0.7,
                color=cores[i % len(cores)],
                label=rf"Simulação $dt=\frac{{1}}{{10}}$ ({i + 1})",
            )

        ax.set_title(nome, fontsize=22, fontweight="bold", pad=12)
        ax.set_xlabel("Dias", fontsize=18, labelpad=10)
        ax.set_ylabel("Preço", fontsize=18, labelpad=10)
        ax.legend(
            frameon=True,
            facecolor="white",
            edgecolor="lightgray",
            framealpha=0.95,
            fancybox=True,
            shadow=False,
            fontsize=13,
            loc="best",
        )
        texto = (
            rf"Original: $\mu={m:.4f}$, $\sigma={sigma:.4f}$" "\n"
            rf"Recalibrado: $\mu={m_novo:.4f}$, $\sigma={sigma_novo:.4f}$"
        )
        ax.text(
            0.5,
            -0.32,
            texto,
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=18,
            bbox=dict(facecolor="white", edgecolor="lightgray", boxstyle="round,pad=0.5", alpha=0.95),
        )
        ax.grid(False)
        ax.tick_params(axis="both", labelsize=12, width=1.2)

    _fig, _axes = plt.subplots(1, 3, figsize=(24, 9), sharey=False)
    _plot_comparacao_escalas(PETR4, "PETR4", _axes[0])
    _plot_comparacao_escalas(VALE, "VALE3", _axes[1])
    _plot_comparacao_escalas(MGLU3, "MGLU3", _axes[2])
    _fig.tight_layout()

    mo.vstack(
        [
            mo.md(
                r"""
                ## 1D · Mudança de Escala Temporal ($\Delta t = 1/10$)

                Refinamos a discretização: em vez de um passo por dia ($\Delta t = 1$),
                usamos **10 passos por dia** ($\Delta t = 1/10$), suavizando a trajetória.

                No modelo log-normal, o log-*jump* acumulado em $\Delta t$ tem média e
                variância proporcionais a $\Delta t$:

                $$\ln\!\left(\frac{S_{t+\Delta t}}{S_t}\right) \sim \mathcal{N}\!\left(\mu_{\text{novo}} \Delta t, \; \sigma_{\text{novo}}^2 \Delta t\right).$$

                Recalibração dos parâmetros:

                - média do log-*jump* escala linearmente: $\mu_{\text{novo}} = \ln(m) \cdot \Delta t$;
                - desvio-padrão escala com a raiz: $\sigma_{\text{novo}} = \sigma \cdot \sqrt{\Delta t}$;
                - logo o fator médio por passo é $m_{\text{novo}} = m^{\Delta t}$.
                """
            ),
            mo.as_html(_fig),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md(
        r"""
        ## 2 · Modelo Binomial × Black–Scholes

        Comparamos a precificação de uma **call europeia** pelo **modelo binomial**
        (discreto) com a fórmula fechada de **Black–Scholes** (contínua). Queremos verificar
        numericamente que o binomial **converge** para Black–Scholes quando o número de
        passos $N \to \infty$ (isto é, $\Delta t \to 0$).

        ### Ativo, *strike* e vencimento

        Escolhemos a **PETR4**. O *strike* $K$ foi fixado próximo ao preço *spot* $S_0$,
        evitando uma opção profundamente *in-the-money* ou *out-of-the-money* — o que
        trivializaria o valor do contrato.
        """
    )
    return


@app.cell
def _(PETR4, mo, np, precificar_call_binomial):
    S0_petr = PETR4["Close"].iloc[-1]
    K_petr = round(S0_petr, 2)
    T_dias = 40
    r_petr = 0.01
    sigma_petr = PETR4["Jumps"].std()

    _dt = 1
    _u_petr = np.exp(sigma_petr * np.sqrt(_dt))
    _d_petr = np.exp(-sigma_petr * np.sqrt(_dt))
    _preco_call_bin, _, _ = precificar_call_binomial(S0_petr, K_petr, _u_petr, _d_petr, r_petr, T_dias)

    _resultado = (
        "| Parâmetro | Valor |\n|:--|--:|\n"
        f"| Preço atual PETR4 ($S_0$) | {S0_petr:.2f} |\n"
        f"| Strike ($K$) | {K_petr:.2f} |\n"
        f"| Períodos ($N$) | {T_dias} |\n"
        f"| Fator de subida ($u$) | {_u_petr:.6f} |\n"
        f"| Fator de descida ($d$) | {_d_petr:.6f} |\n"
        f"| **Preço da Call (Binomial)** | **{_preco_call_bin:.6f}** |"
    )
    mo.vstack(
        [
            mo.md(
                r"""
                ## 2A · Modelo Binomial para a Call Europeia

                A cada passo $\Delta t$ o preço sobe por $u$ ou desce por $d$:

                $$u = e^{\sigma \sqrt{\Delta t}}, \qquad d = e^{-\sigma \sqrt{\Delta t}}.$$

                A **probabilidade risco-neutra** $p$ iguala o retorno esperado à taxa livre
                de risco $r$:

                $$p = \frac{(1+r) - d}{u - d}.$$

                O preço da *call* sai por **indução reversa** na árvore: a partir dos *payoffs*
                no vencimento $\max(S_T - K, 0)$, calculamos o valor esperado descontado em
                cada nó até a raiz.
                """
            ),
            mo.md(_resultado),
        ]
    )
    return K_petr, S0_petr, T_dias, r_petr, sigma_petr


@app.cell
def _(K_petr, S0_petr, T_dias, mo, np, plt, precificar_call_binomial, r_petr, sigma_petr):
    def _convergencia_binomial(S0, K, sigma, r, T, N_list):
        precos = []
        for N in N_list:
            dt = T / N
            u = np.exp(sigma * np.sqrt(dt))
            d = np.exp(-sigma * np.sqrt(dt))
            r_dt = (1 + r) ** dt - 1
            preco, _, _ = precificar_call_binomial(S0, K, u, d, r_dt, N)
            precos.append(preco)
        return precos

    N_list = [10, 20, 40, 80, 160, 320, 640]
    precos_conv = _convergencia_binomial(S0_petr, K_petr, sigma_petr, r_petr, T_dias, N_list)

    _fig = plt.figure(figsize=(10, 6))
    plt.plot(N_list, precos_conv, "bo-", linewidth=2, markersize=8)
    plt.axhline(
        y=precos_conv[-1], color="r", linestyle="--", label=f"Convergência ≈ {precos_conv[-1]:.4f}"
    )
    plt.title(r"Convergência do Modelo Binomial ($\Delta t \to 0$)")
    plt.xlabel("N (número de passos)")
    plt.ylabel("Preço do Call")
    plt.xscale("log")
    plt.legend()
    plt.grid(True, alpha=0.3)

    _tabela = "| $N$ | Preço da Call |\n|--:|--:|\n" + "\n".join(
        f"| {N} | {p:.6f} |" for N, p in zip(N_list, precos_conv)
    )
    mo.vstack(
        [
            mo.md(
                r"""
                ## 2B · Convergência do Modelo Binomial ($\Delta t \to 0$)

                Pelo **Teorema do Limite Central**, ao aumentar $N$ a distribuição do preço
                terminal $S_T$ converge para uma log-normal — a hipótese de Black–Scholes.
                Logo, o preço da *call* binomial deve **convergir** para o de Black–Scholes.

                Testamos $N \in \{10, 20, 40, 80, 160, 320, 640\}$. Para cada $N$:
                recalculamos $u = e^{\sigma \sqrt{\Delta t}}$ e $d = e^{-\sigma \sqrt{\Delta t}}$,
                ajustamos a taxa $r_{\Delta t} = (1+r)^{\Delta t} - 1$ e precificamos a *call*.
                O gráfico (escala log) mostra a estabilização.
                """
            ),
            mo.as_html(_fig),
            mo.md(_tabela),
        ]
    )
    return (precos_conv,)


@app.cell
def _(K_petr, S0_petr, T_dias, mo, norm, np, precos_conv, r_petr, sigma_petr):
    def _black_scholes_call(S0, K, r, sigma, T):
        d1 = (np.log(S0 / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        call = S0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
        return call, d1, d2

    _T_anos = T_dias / 252
    _r_anual = r_petr * 252
    _sigma_anual = sigma_petr * np.sqrt(252)
    _preco_bs, _d1, _d2 = _black_scholes_call(S0_petr, K_petr, _r_anual, _sigma_anual, _T_anos)
    _preco_bin = precos_conv[-1]

    _resultado = (
        "**Parâmetros (anualizados, base 252):** "
        f"$S_0={S0_petr:.2f}$, $K={K_petr:.2f}$, "
        f"$r={_r_anual:.4f}$, $\\sigma={_sigma_anual:.4f}$, $T={_T_anos:.4f}$\n\n"
        "| Método | Preço da Call |\n|:--|--:|\n"
        f"| Black–Scholes (fórmula fechada) | {_preco_bs:.6f} |\n"
        f"| Binomial ($N=640$) | {_preco_bin:.6f} |\n"
        f"| **Diferença absoluta** | **{abs(_preco_bs - _preco_bin):.6f}** |\n\n"
        f"$d_1 = {_d1:.6f}$, $d_2 = {_d2:.6f}$, "
        f"$N(d_1) = {norm.cdf(_d1):.6f}$, $N(d_2) = {norm.cdf(_d2):.6f}$"
    )
    mo.vstack(
        [
            mo.md(
                r"""
                ## 2C · Comparação com a Fórmula de Black–Scholes

                $$C = S_0 \, \Phi(d_1) - K e^{-rT} \, \Phi(d_2),$$

                $$d_1 = \frac{\ln(S_0/K) + (r + \sigma^2/2)\,T}{\sigma \sqrt{T}}, \qquad d_2 = d_1 - \sigma \sqrt{T},$$

                com $\Phi$ a CDF da normal padrão. Convertendo os parâmetros diários para
                anuais (base 252 dias úteis): $\sigma_{\text{anual}} = \sigma_{\text{diária}} \sqrt{252}$,
                $r_{\text{anual}} = 252\, r_{\text{diária}}$ e $T_{\text{anos}} = T_{\text{dias}}/252$.
                """
            ),
            mo.md(_resultado),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md(
        r"""
        ## 3 · Monte Carlo para Contratos Não-*Vanilla*

        1. Simular $M$ trajetórias do ativo sob a **medida risco-neutra**;
        2. calcular o *payoff* do contrato em cada trajetória;
        3. tirar a média e descontar pela taxa livre de risco:

        $$V = e^{-rT}\, \mathbb{E}^{\mathbb{Q}}\!\left[\text{payoff}\right] \approx \frac{e^{-rT}}{M} \sum_{i=1}^{M} \text{payoff}^{(i)} .$$

        **Parâmetros do experimento:** $S_0 = 10$, $r = 1\%$, $N = 40$, $u = 1.13$,
        $d = 0.85$, $K = 45$, com $p = \dfrac{(1+r) - d}{u - d}$.

        ### *Put* asiática europeia

        O *payoff* depende da **média** dos preços ao longo da trajetória:

        $$f(S_0, \dots, S_N) = \left(K - \frac{1}{N+1}\sum_{t=0}^{N} S_t\right)^{+}.$$
        """
    )
    return


@app.cell
def _(mo, np):
    S0_3 = 10.0
    r_3 = 0.01
    N_3 = 40
    u_3 = 1.13
    d_3 = 0.85
    K_3 = 45.0
    MAX_list = [200, 400, 800, 1600]

    def _simular_trajetoria(S0, u, d, N, p):
        S = [S0]
        for _ in range(N):
            S.append(S[-1] * (u if np.random.random() < p else d))
        return S

    def _monte_carlo_asian_put(S0, u, d, r, N, K, M):
        p = ((1 + r) - d) / (u - d)
        payoffs = []
        for _ in range(M):
            S = _simular_trajetoria(S0, u, d, N, p)
            payoffs.append(max(K - np.mean(S), 0.0))
        preco = np.mean(payoffs) / (1 + r) ** N
        erro = np.std(payoffs) / np.sqrt(M) / (1 + r) ** N
        return preco, erro

    _n_rep = 10
    resultados = {}
    for _MAX in MAX_list:
        _precos = []
        _erros = []
        for _ in range(_n_rep):
            _p, _e = _monte_carlo_asian_put(S0_3, u_3, d_3, r_3, N_3, K_3, _MAX)
            _precos.append(_p)
            _erros.append(_e)
        resultados[_MAX] = {
            "media": np.mean(_precos),
            "std": np.std(_precos),
            "erro_medio": np.mean(_erros),
        }

    preco_exato = resultados[1600]["media"]

    _tabela = "| $M$ | Média | Desvio entre repetições | Erro MC médio |\n|--:|--:|--:|--:|\n" + "\n".join(
        f"| {M} | {resultados[M]['media']:.6f} | {resultados[M]['std']:.6f} | {resultados[M]['erro_medio']:.6f} |"
        for M in MAX_list
    )
    mo.vstack(
        [
            mo.md(
                r"""
                ## 3A · Monte Carlo com Diferentes Valores de $M$

                Pela **Lei dos Grandes Números**, a média amostral converge para o valor
                esperado quando $M \to \infty$. Testamos $M \in \{200, 400, 800, 1600\}$;
                para cada $M$ repetimos a simulação **10 vezes** e calculamos a média do
                preço, o desvio-padrão entre repetições e o erro padrão médio
                $\text{SE} = \sigma_{\text{payoffs}}/\sqrt{M}$. O valor de referência é o de
                $M = 1600$ (maior número de simulações).
                """
            ),
            mo.md(_tabela),
            mo.md(f"**Valor de referência** ($M = 1600$): **{preco_exato:.6f}**"),
        ]
    )
    return K_3, MAX_list, N_3, S0_3, d_3, preco_exato, r_3, resultados, u_3


@app.cell
def _(MAX_list, mo, plt, preco_exato, resultados):
    erros_abs = [abs(resultados[m]["media"] - preco_exato) for m in MAX_list]

    _fig = plt.figure(figsize=(10, 6))
    plt.loglog(MAX_list, erros_abs, "bo-", linewidth=2, markersize=10)
    plt.title("Erro do Monte Carlo vs. Número de Simulações (log-log)")
    plt.xlabel("M (número de simulações)")
    plt.ylabel("Erro absoluto")
    plt.grid(True, alpha=0.3, which="both")

    _tabela = "| $M$ | Erro absoluto |\n|--:|--:|\n" + "\n".join(
        f"| {m} | {e:.8f} |" for m, e in zip(MAX_list, erros_abs)
    )
    mo.vstack(
        [
            mo.md(
                r"""
                ## 3B · Gráfico do Erro em Escala Log–Log

                Plotamos o **erro absoluto** do preço estimado em função de $M$, ambos em
                escala logarítmica:

                $$\text{Erro}(M) = \left| \hat{V}_M - V_{\text{exato}} \right|,$$

                onde $\hat{V}_M$ é a média sobre as 10 repetições e $V_{\text{exato}}$ é o
                preço de referência ($M = 1600$).
                """
            ),
            mo.as_html(_fig),
            mo.md(_tabela),
        ]
    )
    return (erros_abs,)


@app.cell
def _(MAX_list, erros_abs, mo, np, plt):
    _MAX_reg = MAX_list[:-1]  # exclui M=1600 (erro de referência = 0)
    _erros_reg = erros_abs[:-1]
    _coefs = np.polyfit(np.log(_MAX_reg), np.log(_erros_reg), 1)
    _b = _coefs[0]
    _a = _coefs[1]

    _fig = plt.figure(figsize=(10, 6))
    plt.loglog(_MAX_reg, _erros_reg, "bo-", linewidth=2, markersize=10, label="Erro observado")
    plt.loglog(
        _MAX_reg,
        np.exp(_a) * np.array(_MAX_reg) ** _b,
        "r--",
        linewidth=2,
        label=f"Ajuste linear (inclinação = {_b:.4f})",
    )
    plt.title("Convergência do Monte Carlo — Regressão Linear (log-log)")
    plt.xlabel("M (número de simulações)")
    plt.ylabel("Erro absoluto")
    plt.legend()
    plt.grid(True, alpha=0.3, which="both")

    mo.vstack(
        [
            mo.md(
                r"""
                ## 3C · Regressão Linear e Ordem de Convergência

                Supondo $\text{Erro}(M) \approx C \cdot M^{\beta}$, temos
                $\ln(\text{Erro}) = \ln C + \beta \ln M$. Ajustamos uma reta aos pontos
                $(\ln M, \ln \text{Erro})$ e extraímos $\beta$.

                A teoria prevê $\beta = -0{,}5$, pois o erro padrão é $O(1/\sqrt{M})$. Um valor
                próximo confirma a implementação. Excluímos $M = 1600$ (valor de referência,
                erro nulo por definição).
                """
            ),
            mo.as_html(_fig),
            mo.md(
                f"**Resultado:** inclinação estimada $\\beta = {_b:.4f}$ — "
                "esperado $-0.5$, pois o erro decai como $1/\\sqrt M$."
            ),
        ]
    )
    return


@app.cell
def _(K_3, N_3, S0_3, d_3, mo, np, preco_exato, r_3, u_3):
    def _mc_asian_put_barrier(S0, u, d, r, N, K, B, M):
        p = ((1 + r) - d) / (u - d)
        payoffs = []
        for _ in range(M):
            S = [S0]
            ativado = True
            for _ in range(N):
                S.append(S[-1] * (u if np.random.random() < p else d))
                if S[-1] < B:
                    ativado = False
                    break
            payoffs.append(max(K - np.mean(S), 0.0) if ativado else 0.0)
        preco = np.mean(payoffs) / (1 + r) ** N
        erro = np.std(payoffs) / np.sqrt(M) / (1 + r) ** N
        return preco, erro

    _S_esperado = S0_3 * (1 + r_3) ** N_3
    _M = 1600
    _linhas = []
    for _B in [5.0, 6.0, 7.0, 8.0, 9.0]:
        _preco_bo, _erro_bo = _mc_asian_put_barrier(S0_3, u_3, d_3, r_3, N_3, K_3, _B, _M)
        _red = (1 - _preco_bo / preco_exato) * 100 if preco_exato > 0 else 0
        _linhas.append(f"| {_B:.1f} | {_preco_bo:.4f} ± {_erro_bo:.4f} | {_red:.2f}% |")

    _tabela = (
        "| Barreira $B$ | Preço (± erro MC) | Redução vs. sem barreira |\n|--:|--:|--:|\n"
        + "\n".join(_linhas)
    )
    mo.vstack(
        [
            mo.md(
                r"""
                ## 3D · *Put* Asiática com Barreira (*Down-and-Out*)

                Numa barreira **down-and-out** (*knock-out*): se o preço **cair abaixo de $B$**
                em qualquer instante, a opção é **cancelada** ($payoff = 0$); caso contrário, o
                *payoff* é o da *put* asiática usual:

                $$f(S_0, \dots, S_N) = \begin{cases} \left(K - \frac{1}{N+1}\sum_{t=0}^{N} S_t\right)^{+} & \text{se } S_t \geq B \;\, \forall t, \\[4pt] 0 & \text{se } \exists\, t : S_t < B. \end{cases}$$

                Sob a medida risco-neutra, $\mathbb{E}^{\mathbb{Q}}[S_N] = S_0 (1+r)^N$.
                Variamos $B \in \{5, 6, 7, 8, 9\}$ para investigar como a probabilidade de
                *knock-out* afeta o preço.
                """
            ),
            mo.md(
                f"Valor esperado risco-neutro $E[S_N] = S_0(1+r)^N \\approx {_S_esperado:.4f}$ "
                "(e $K = 45$, bem acima — daí o valor alto da *put*):\n\n" + _tabela
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
