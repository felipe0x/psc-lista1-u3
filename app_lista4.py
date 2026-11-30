"""
app_lista4.py — resolução passo a passo da Lista 4 da 3ª unidade (DCA-3701).

O que este arquivo faz
----------------------
Resolve os dois exercícios da Lista 4 mostrando as contas intermediárias:
forma canônica controlável de G(s), discretização com T = 1 s e projeto do
seguidor de referência para degrau em dois sistemas discretos.

A teoria e as fórmulas seguem o capítulo 7 do SisContr.pdf e a tabela da lista:
    G(T) = e^{AT},   H(T) = integral_0^T e^{At} B dt      (7.11.1)
    Gh = [G H; 0 0], Hh = [0; 1]                          (7.18)
    Khat = -[0 ... 1] Wh^-1 q_c(Gh),  Wh = [Hh Gh Hh ...]  (tabela)
    [k2 k1] = ([0 ... 0 1] - Khat) M^-1,  M = [G-I H; CG CH]
    u(k) = -k2 x(k) + k1 v(k),  v(k) = v(k-1) + r(k) - y(k)

Reaproveitamento dos apps anteriores
------------------------------------
Formatação, controlabilidade, polinômio desejado, q(A), Ackermann e
autovalores vêm de `app_lista1.py`. O item 1a usa `bloco_canonica` de
`app_lista2.py`, e a conferência final usa `mesmos_polos` do mesmo arquivo.
Este arquivo contém apenas o que é específico do domínio discreto.

Atenção ao sinal: a tabela define Khat = -[0 ... 1] Wh^-1 q_c(Gh) e imprime
a conversão como [Khat + [0 1]] M^-1. Como Khat já carrega o sinal negativo,
a forma consistente com a lei u = -k2 x + k1 v é [0 1] - Khat. Usar
Khat + [0 1] troca o sinal e não aloca os pólos pedidos. A fórmula
literal foi testada fora do app: ela produz pólos fora do conjunto pedido;
o app usa a forma corrigida.

Como rodar
----------
    streamlit run app_lista4.py

Organização do arquivo (leia de cima para baixo)
------------------------------------------------
    1. IMPORTS E SÍMBOLOS    — o que vem dos outros apps e os símbolos z e t
    2. CONTAS DISCRETAS      — o que é próprio da Lista 4
    3. BLOCOS DE APRESENTAÇÃO — cada bloco desenha um passo na tela
    4. DADOS DA LISTA        — polinômios, matrizes e pólos dos exercícios
    5. INTERFACE             — barra lateral e as duas abas

A última parte fica dentro de `if __name__ == "__main__":` para que o arquivo
possa ser importado em testes sem abrir a interface.
"""

# ---------------------------------------------------------------------------
# 1. IMPORTS E SÍMBOLOS
# ---------------------------------------------------------------------------
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import sympy as sp
import streamlit as st

# Funções genéricas dos apps anteriores. Não são redefinidas aqui.
from app_lista1 import (
    latex_matriz,             # matriz sympy -> LaTeX
    mostrar_matriz,           # desenha "nome = matriz"
    passo,                    # cabeçalho "Passo n — título"
    matriz_controlabilidade,  # U = [B AB ... A^(n-1)B], serve para Wh
    q_de_A,                   # q(A) = A^m + a1 A^(m-1) + ... + am I
    ackermann_k,              # K = -[0...1] U^-1 q_c(A)
    autovalores,              # autovalores ordenados, com multiplicidade
)
from app_lista2 import (
    bloco_canonica,           # itens de forma canônica, com conferência de G(s)
    mesmos_polos,             # compara multiconjuntos de pólos
)

# Variável z do domínio discreto e tempo contínuo t para a integral de H.
z = sp.symbols("z")
t = sp.symbols("t", real=True)


# ---------------------------------------------------------------------------
# 2. CONTAS DISCRETAS
# ---------------------------------------------------------------------------
def discretizar(A, B, T):
    """Devolve (G, H) do sistema amostrado com período T.

    G = exp(A*T) e H = integral_0^T exp(A*t) B dt. A integral é calculada com
    a exponencial de matriz em vez de (G - I)*A^-1*B porque A pode ser
    singular: no item 1, A = [[0,1],[0,-1]] tem autovalor zero.
    """
    G = sp.simplify(sp.exp(A * T))
    H = sp.simplify(sp.integrate(sp.exp(A * t) * B, (t, 0, T)))
    return G, H


def sistema_aumentado_discreto(G, H):
    """Monta Gh = [[G, H],[0, 0]] e Hh = [0; 1].

    É a dinâmica dos desvios xi = [x_e; u_e] da eq. (7.18): x_e(k+1) =
    G x_e(k) + H u_e(k) e u_e(k+1) = w(k). Quem recebe realimentação de
    estados é este sistema de n+1 estados, não a planta original.
    """
    n = G.shape[0]
    Gh = sp.Matrix.vstack(sp.Matrix.hstack(G, H), sp.zeros(1, n + 1))
    Hh = sp.Matrix.vstack(sp.zeros(n, 1), sp.Matrix([[1]]))
    return Gh, Hh


def matriz_M(G, H, C):
    """M = [[G - I, H], [C G, C H]], da eq. (7.48)."""
    return sp.Matrix.vstack(
        sp.Matrix.hstack(G - sp.eye(G.shape[0]), H),
        sp.Matrix.hstack(C * G, C * H),
    )


def ganhos_seguidor_discreto(G, H, C, polos):
    """Devolve (k2, k1, Khat) do seguidor de degrau.

    Khat = -[0 ... 1] Wh^-1 q_c(Gh), exatamente como na tabela da lista.
    Como Khat já é negativo, a conversão correta é
    [k2 k1] = ([0 ... 0 1] - Khat) M^-1.
    """
    n = G.shape[0]
    Gh, Hh = sistema_aumentado_discreto(G, H)
    Khat = ackermann_k(Gh, Hh, polos)

    M = matriz_M(G, H, C)
    if sp.simplify(M.det()) == 0:
        raise ValueError("M singular: a planta tem zero de transmissão em z = 1.")

    e = sp.zeros(1, n + 1)
    e[0, n] = 1
    k = sp.simplify((e - Khat) * M.inv())
    return k[:, :n], sp.simplify(k[0, n]), Khat


def malha_fechada_discreta(G, H, C, k2, k1):
    """Matriz dinâmica da eq. (7.46), com estado [x; u].

    Seus autovalores devem coincidir com os pólos pedidos.
    """
    return sp.Matrix.vstack(
        sp.Matrix.hstack(G, H),
        sp.Matrix.hstack(
            k2 - k2 * G - k1 * (C * G),
            sp.Matrix([[1 - (k2 * H)[0] - k1 * (C * H)[0]]]),
        ),
    )


def estavel_discreto(polos):
    """Todo pólo deve ter módulo menor que 1 (disco unitário)."""
    return all(abs(complex(sp.N(p))) < 1 for p in polos)


# ---------------------------------------------------------------------------
# 3. BLOCOS DE APRESENTAÇÃO
# ---------------------------------------------------------------------------
def bloco_discretizacao(A, B, C, T):
    """Item 1b: matriz de transição, matriz H e conferência do mapeamento."""
    passo(1, "Matriz de transição G(T) = e^{AT}")
    st.caption("A amostragem transforma a dinâmica contínua em x(k+1) = G x(k) + H u(k). "
               "G é a exponencial de matriz calculada em A*T.")
    G, H = discretizar(A, B, T)
    mostrar_matriz("e^{At}", sp.exp(A * t))
    mostrar_matriz("G(T)", G)
    st.latex(r"G(T) \approx " + latex_matriz(sp.N(G, 6)))

    passo(2, "Matriz H(T) = integral de e^{At} B")
    st.caption("Integramos a resposta ao impulso no intervalo de amostragem. "
               "A integral direta evita a inversa de A, que é singular neste exercício.")
    st.latex(r"H(T)=\int_0^T e^{At}B\,dt=\left(\int_0^T e^{At}\,dt\right)B")
    mostrar_matriz("H(T)", H)
    st.latex(r"H(T) \approx " + latex_matriz(sp.N(H, 6)))

    passo(3, "Conferência do mapeamento dos pólos")
    st.caption("Na amostragem, um pólo contínuo s vai para z = e^{sT}. "
               "O pólo em s = 0 vai para z = 1, na fronteira do disco unitário.")
    st.latex(r"\operatorname{eig}(G) \approx " +
             ", ".join(sp.latex(sp.N(v, 6)) for v in autovalores(G)))
    return G, H


def bloco_seguidor_discreto(G, H, C, polos):
    """Projeto do seguidor de degrau no domínio discreto.

    Roteiro: aumentado → teste de controlabilidade → polinômio em z →
    q_c(Gh) → ganho Khat → matriz M e conversão → lei de controle → conferência.
    """
    n = G.shape[0]

    passo(1, "Montar o sistema aumentado de desvios")
    st.caption("Com x_e = x - x(∞) e u_e = u - u(∞), a dinâmica fica em n+1 estados. "
               "É nela que a realimentação de estados atua.")
    Gh, Hh = sistema_aumentado_discreto(G, H)
    mostrar_matriz(r"\widehat{G}", Gh)
    mostrar_matriz(r"\widehat{H}", Hh)

    passo(2, "Testar a controlabilidade do sistema aumentado")
    st.caption("O seguidor só existe se (Gh, Hh) for controlável — é o 'se for possível' "
               "do enunciado. São n+1 colunas, não n. A tabela escreve W_c; aqui usamos "
               "Ŵ_c para deixar claro que a matriz é a do sistema aumentado.")
    Wh = matriz_controlabilidade(Gh, Hh)
    mostrar_matriz(r"\widehat{W}_c", Wh)
    det_Wh = sp.simplify(Wh.det())
    posto = Wh.rank()
    st.latex(r"\det(\widehat{W}_c) = " + sp.latex(det_Wh) +
             r"\qquad \operatorname{posto}(\widehat{W}_c) = " + str(posto))
    if posto < n + 1:
        st.error(f"posto(Wh) = {posto} < {n + 1} → aumentado não controlável. "
                 "Não existe seguidor com os pólos pedidos.")
        return None
    st.success(f"posto(Wh) = {n + 1} → aumentado controlável; os pólos podem ser alocados.")

    passo(3, "Polinômio característico desejado em z")
    pd_z = sp.expand(sp.prod([z - p for p in polos]))
    coefs = sp.Poly(pd_z, z).all_coeffs()
    st.latex(r"\Delta_d(z) = " + sp.latex(pd_z))
    st.latex(r", \quad ".join(rf"a_{{{i}}} = {sp.latex(coefs[i])}"
                             for i in range(1, len(coefs))))

    passo(4, "Cálculo de q_c(Gh)")
    st.caption("Mesma combinação do polinômio desejado, com Gh no lugar de z.")
    qc = q_de_A(Gh, coefs)
    st.latex(r"q_c(\widehat{G}) = " + latex_matriz(qc))

    passo(5, "Matriz Wh e sua inversa")
    mostrar_matriz(r"\widehat{W}_c^{-1}", Wh.inv())

    passo(6, "Ganho Khat do sistema aumentado")
    st.caption("Khat = -[0 ... 1] Wh^-1 q_c(Gh), como na tabela da lista. "
               "O sinal negativo já está embutido em `ackermann_k`.")
    Khat = ackermann_k(Gh, Hh, polos)
    mostrar_matriz(r"\widehat{K}", Khat)

    passo(7, "Matriz M e conversão para k2 e k1")
    M = matriz_M(G, H, C)
    mostrar_matriz("M", M)
    det_M = sp.simplify(M.det())
    st.latex(r"\det(M) = " + sp.latex(det_M))
    if det_M == 0:
        st.error("M singular: a planta tem zero de transmissão em z = 1, "
                 "e a conversão para k2 e k1 não existe.")
        return None
    mostrar_matriz(r"M^{-1}", M.inv())
    k2, k1, Khat = ganhos_seguidor_discreto(G, H, C, polos)
    e = sp.zeros(1, n + 1)
    e[0, n] = 1
    mostrar_matriz(r"[0\;\cdots\;0\;1] - \widehat{K}", e - Khat)
    st.latex(r"[k_2\;\;k_1] = \left([0\;\cdots\;0\;1]-\widehat{K}\right)M^{-1}")
    mostrar_matriz("k_2", k2)
    st.latex(r"k_1 = " + sp.latex(k1))
    st.latex(r"u(k) = -k_2 x(k) + k_1 v(k), \qquad v(k)=v(k-1)+r(k)-y(k)")

    passo(8, "Conferência: autovalores da malha fechada")
    st.caption("Montamos a matriz da eq. (7.46) e comparamos seus autovalores com os pólos pedidos.")
    Acl = malha_fechada_discreta(G, H, C, k2, k1)
    mostrar_matriz(r"A_{cl}", Acl)
    eigs = autovalores(Acl)
    st.latex(r"\operatorname{eig}(A_{cl}) \approx " +
             ", ".join(sp.latex(sp.N(v, 6)) for v in eigs))
    if not mesmos_polos(eigs, polos):
        st.error("Os autovalores de A_cl não coincidem com os pólos pedidos — "
                 "confira o acoplamento dos sinais na conversão dos ganhos.")
    elif not estavel_discreto(eigs):
        st.warning("Pólos alocados corretamente, mas fora do disco unitário: "
                   "o erro de rastreamento não tende a zero.")
    else:
        st.success("Pólos alocados corretamente e dentro do disco unitário. "
                   "O erro de rastreamento tende a zero.")
    return k2, k1


# ---------------------------------------------------------------------------
# 4. DADOS DA LISTA
# ---------------------------------------------------------------------------
# Exercício 1: G(s) = (3s - 2)/(s^2 + s). Denominador mônico.
NUM1 = [3, -2]
DEN1 = [1, 1, 0]
T = 1

# Pólos pedidos no item 1c: 0,5 ± 0,2i e -0,1. Frações exatas.
POLOS_1 = [sp.Rational(1, 2) + sp.I / 5,
           sp.Rational(1, 2) - sp.I / 5,
           -sp.Rational(1, 10)]

# Exercício 2: sistema discreto dado em espaço de estados.
G2 = sp.Matrix([[1, 0, 2],
                [0, 1, 0],
                [2, 3, -1]])
H2 = sp.Matrix([-1, 2, 0])
C2 = sp.Matrix([[1, 0, 1]])

# Pólos pedidos: ±0,5 ± 0,5i (quatro pólos, porque n = 3).
POLOS_2 = [sp.Rational(1, 2) + sp.I / 2,
           sp.Rational(1, 2) - sp.I / 2,
           -sp.Rational(1, 2) + sp.I / 2,
           -sp.Rational(1, 2) - sp.I / 2]


# ---------------------------------------------------------------------------
# 5. INTERFACE
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    st.set_page_config(page_title="Lista 4 — 3ª unidade", layout="wide")

    st.title("Lista 4 da 3ª unidade — resolução passo a passo")
    st.caption("DCA-3701 · Projeto de Sistemas de Controle · fórmulas do capítulo 7 do SisContr.pdf "
               "e da tabela da Lista 4")

    with st.sidebar:
        st.header("Convenções")
        st.markdown(
            "- Planta discreta: $x(k+1)=Gx(k)+Hu(k)$, $y(k)=Cx(k)$\n"
            "- Amostragem: $G=e^{AT}$ e $H=\\int_0^T e^{At}B\\,dt$\n"
            "- Erro: $v(k)=v(k-1)+r(k)-y(k)$\n"
            "- Lei de controle: $u(k)=-k_2x(k)+k_1v(k)$\n"
            "- Aumentado: $\\widehat{G}=\\begin{bmatrix}G&H\\\\0&0\\end{bmatrix}$, "
            "$\\widehat{H}=\\begin{bmatrix}0\\\\1\\end{bmatrix}$\n"
            "- Conversão: $[k_2\\;k_1]=([0\\;\\cdots\\;0\\;1]-\\widehat{K})M^{-1}$, "
            "$M=\\begin{bmatrix}G-I&H\\\\CG&CH\\end{bmatrix}$\n"
            "- Estabilidade discreta: $|z|<1$"
        )
        st.markdown("**Fórmula central (Ackermann no aumentado)**")
        st.latex(r"\widehat{K}=-[0\;\cdots\;1]\,\widehat{W}_c^{-1}q_c(\widehat{G})")
        st.latex(r"\widehat{W}_c=[\widehat{H}\;\widehat{G}\widehat{H}\;\cdots\;\widehat{G}^{\,n}\widehat{H}]")
        st.divider()
        st.markdown("**Atenção ao sinal da conversão**")
        st.markdown("A tabela imprime $[\\widehat{K}+[0\\;1]]M^{-1}$, mas "
                    "$\\widehat{K}$ já é negativo. A forma consistente com "
                    "$u=-k_2x+k_1v$ é $[0\\;1]-\\widehat{K}$; a forma literal "
                    "troca o sinal e não aloca os pólos pedidos.")
        st.divider()
        st.markdown("As funções de conta compartilhadas vêm de `app_lista1.py` e "
                    "`app_lista2.py`. As contas são exatas (sympy); apenas os "
                    "autovalores de conferência são numéricos.")

    aba1, aba2 = st.tabs(["1 · G(s) → discreto", "2 · Sistema 3×3"])

    with aba1:
        st.header("Exercício 1 — de G(s) ao seguidor discreto")
        st.latex(r"G(s)=\frac{3s-2}{s^{2}+s}")

        st.subheader("a) Forma canônica controlável")
        A1, B1, C1 = bloco_canonica(NUM1, DEN1, "controlavel")

        st.divider()

        st.subheader("b) Discretização com T = 1 s")
        st.caption("Usamos a realização do item (a). O período de amostragem é 1 s.")
        G1, H1 = bloco_discretizacao(A1, B1, C1, T)

        st.divider()

        st.subheader("c) Seguidor de degrau — pólos 0,5 ± 0,2i e -0,1")
        st.caption("A planta tem n = 2, então o aumentado tem 3 estados e são 3 pólos a alocar.")
        bloco_seguidor_discreto(G1, H1, C1, POLOS_1)

    with aba2:
        st.header("Exercício 2 — seguidor no sistema 3×3")
        mostrar_matriz("G", G2)
        mostrar_matriz("H", H2)
        mostrar_matriz("C", C2)

        st.subheader("Seguidor de degrau — pólos ±0,5 ± 0,5i")
        st.caption("A planta tem n = 3, então o aumentado tem 4 estados. "
                   "O teste de controlabilidade decide se o projeto é possível.")
        bloco_seguidor_discreto(G2, H2, C2, POLOS_2)
