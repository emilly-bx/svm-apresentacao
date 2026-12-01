"""
SVM (Máquinas de Vetores de Suporte) - Membro 1
Intuição: hiperplano, margem, vetores de suporte e efeito do parâmetro C.

Gera 4 figuras (salvas em ./figuras) e imprime uma verificação numérica.
Requisitos: numpy, matplotlib, scikit-learn
Uso: python membro1_margem.py
"""
import os

import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.datasets import make_blobs

SEED = 42
np.random.seed(SEED)
plt.rcParams["figure.figsize"] = (6, 5)
plt.rcParams["font.size"] = 11

PASTA_FIGURAS = "figuras"
os.makedirs(PASTA_FIGURAS, exist_ok=True)


def salvar(nome):
    """Salva a figura atual em PNG e a exibe."""
    plt.savefig(os.path.join(PASTA_FIGURAS, nome), dpi=150, bbox_inches="tight")
    plt.show()


# ---------- Dados: duas nuvens próximas, linearmente separáveis ----------
X1, y1 = make_blobs(n_samples=60, centers=2, cluster_std=2.3, random_state=SEED)


def plot_margem(C, X=X1, y=y1, ax=None):
    """Treina um SVM linear e plota hiperplano, margens e vetores de suporte."""
    modelo = SVC(kernel="linear", C=C).fit(X, y)

    if ax is None:
        _, ax = plt.subplots()
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm", edgecolors="k", s=35)

    # grade para desenhar a função de decisão f(x) = w·x + b
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    xx, yy = np.meshgrid(np.linspace(*xlim, 200), np.linspace(*ylim, 200))
    Z = modelo.decision_function(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

    # hiperplano (f = 0, linha cheia) e margens (f = -1 e +1, tracejadas)
    ax.contour(xx, yy, Z, levels=[-1, 0, 1], colors="k",
               linestyles=["--", "-", "--"])
    ax.scatter(*modelo.support_vectors_.T, s=140, facecolors="none",
               edgecolors="k", linewidths=1.5)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)

    largura = 2 / np.linalg.norm(modelo.coef_[0])
    ax.set_title(f"C = {C}\nvetores de suporte: {len(modelo.support_vectors_)} | "
                 f"largura da margem: {largura:.2f}")
    return modelo


def figura1_exemplo():
    """Hiperplano, margens e vetores de suporte para um único valor de C."""
    plot_margem(C=0.1)
    salvar("fig1_exemplo.png")


def figura2_efeito_de_c():
    """Comparação de C = 0.01, 0.1 e 10 lado a lado."""
    _, axs = plt.subplots(1, 3, figsize=(16, 4.8))
    for ax, C in zip(axs, [0.01, 0.1, 10]):
        plot_margem(C, ax=ax)
    plt.tight_layout()
    salvar("fig2_efeito_de_c.png")


def figura3_curvas_c():
    """Largura da margem e nº de vetores de suporte em função de C."""
    Cs = np.logspace(-3, 3, 25)
    larguras, n_suportes = [], []
    for C in Cs:
        m = SVC(kernel="linear", C=C).fit(X1, y1)
        larguras.append(2 / np.linalg.norm(m.coef_[0]))   # largura = 2/||w||
        n_suportes.append(len(m.support_vectors_))

    _, axs = plt.subplots(1, 2, figsize=(13, 4.5))
    axs[0].semilogx(Cs, larguras, "o-")
    axs[0].set_xlabel("C")
    axs[0].set_ylabel("largura da margem (2 / ||w||)")
    axs[0].set_title("Margem diminui conforme C aumenta")
    axs[0].grid(alpha=0.3)

    axs[1].semilogx(Cs, n_suportes, "s-", color="tab:orange")
    axs[1].set_xlabel("C")
    axs[1].set_ylabel("nº de vetores de suporte")
    axs[1].set_title("Menos vetores de suporte com C maior")
    axs[1].grid(alpha=0.3)
    plt.tight_layout()
    salvar("fig3_curvas_c.png")


def figura4_margem_suave_vs_rigida():
    """Efeito de um ponto problemático: margem suave vs. quase rígida."""
    Xo, yo = make_blobs(n_samples=40, centers=[(-2, 0), (2, 0)],
                        cluster_std=0.8, random_state=SEED)
    Xo = np.vstack([Xo, [0.7, 0.0]])   # ponto da classe 0 perto da fronteira
    yo = np.append(yo, 0)

    _, axs = plt.subplots(1, 2, figsize=(13, 4.8))
    plot_margem(0.05, X=Xo, y=yo, ax=axs[0])
    axs[0].set_title("Margem suave (C = 0.05)\n" + axs[0].get_title().split("\n", 1)[1])
    plot_margem(1000, X=Xo, y=yo, ax=axs[1])
    axs[1].set_title("Quase margem rígida (C = 1000)\n" + axs[1].get_title().split("\n", 1)[1])
    plt.tight_layout()
    salvar("fig4_suave_vs_rigida.png")


def verificacao_numerica():
    """Mostra que os vetores de suporte ficam sobre a margem e definem o modelo."""
    modelo = SVC(kernel="linear", C=1000).fit(X1, y1)   # C alto ≈ margem rígida
    w, b = modelo.coef_[0], modelo.intercept_[0]

    print(f"Hiperplano:  {w[0]:.3f}·x1 + {w[1]:.3f}·x2 + {b:.3f} = 0")
    print(f"Largura da margem (2/||w||): {2 / np.linalg.norm(w):.3f}\n")

    print("f(x) dos vetores de suporte (devem ser ≈ ±1):")
    sv = modelo.support_vectors_
    for ponto, f in zip(sv, modelo.decision_function(sv)):
        print(f"  ponto ({ponto[0]:6.2f}, {ponto[1]:6.2f})  ->  f(x) = {f:+.3f}")

    # Só os vetores de suporte importam: retreina SEM os outros pontos
    idx_sv = modelo.support_
    m2 = SVC(kernel="linear", C=1000).fit(X1[idx_sv], y1[idx_sv])
    print(f"\nHiperplano só com os {len(idx_sv)} vetores de suporte: "
          f"{m2.coef_[0][0]:.3f}·x1 + {m2.coef_[0][1]:.3f}·x2 + {m2.intercept_[0]:.3f} = 0")


if __name__ == "__main__":
    figura1_exemplo()
    figura2_efeito_de_c()
    figura3_curvas_c()
    figura4_margem_suave_vs_rigida()
    verificacao_numerica()
