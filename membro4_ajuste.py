# %% [markdown]
# # Membro 4 — Ajuste de hiperparâmetros e comparação de modelos
# Dataset: Breast Cancer (scikit-learn). random_state=42 em tudo.

# %% Imports e dados
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report

RS = 42
X, y = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RS)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RS)

# %% [markdown]
# ## 1) GridSearchCV para C, gamma e kernel
# O StandardScaler fica DENTRO do Pipeline: assim a normalização é refeita
# em cada fold e não há vazamento de dados do fold de validação.

# %% GridSearch
pipe = Pipeline([("scaler", StandardScaler()), ("svm", SVC(random_state=RS))])
param_grid = [
    {"svm__kernel": ["linear"], "svm__C": [0.01, 0.1, 1, 10, 100]},
    {"svm__kernel": ["rbf", "sigmoid"],
     "svm__C": [0.01, 0.1, 1, 10, 100],
     "svm__gamma": [1e-4, 1e-3, 1e-2, 1e-1, 1]},
    {"svm__kernel": ["poly"], "svm__degree": [2, 3],
     "svm__C": [0.1, 1, 10], "svm__gamma": [1e-3, 1e-2, 1e-1]},
]
grid = GridSearchCV(pipe, param_grid, cv=cv, scoring="accuracy", n_jobs=-1)
grid.fit(X_tr, y_tr)

print("Melhores parâmetros:", grid.best_params_)
print(f"Acurácia média (validação cruzada): {grid.best_score_:.4f}")
print(f"Acurácia no teste: {grid.score(X_te, y_te):.4f}")

res = pd.DataFrame(grid.cv_results_)
print("\nMelhor resultado por kernel:")
print(res.groupby("param_svm__kernel")["mean_test_score"].max().round(4))

# %% [markdown]
# ## 2) Heatmap da acurácia em função de C e gamma (kernel RBF)

# %% Heatmap
rbf = res[res["param_svm__kernel"] == "rbf"]
tabela = rbf.pivot_table(index="param_svm__C", columns="param_svm__gamma",
                         values="mean_test_score").sort_index(ascending=False)

fig, ax = plt.subplots(figsize=(7, 5))
im = ax.imshow(tabela.values, cmap="viridis", aspect="auto")
ax.set_xticks(range(tabela.shape[1])); ax.set_xticklabels([f"{g:g}" for g in tabela.columns])
ax.set_yticks(range(tabela.shape[0])); ax.set_yticklabels([f"{c:g}" for c in tabela.index])
ax.set_xlabel("gamma"); ax.set_ylabel("C")
ax.set_title("SVM (RBF): acurácia na validação cruzada (5 folds)")
for i in range(tabela.shape[0]):
    for j in range(tabela.shape[1]):
        v = tabela.values[i, j]
        ax.text(j, i, f"{v:.3f}", ha="center", va="center",
                color="white" if v < tabela.values.max() - 0.03 else "black", fontsize=9)
fig.colorbar(im, label="Acurácia")
plt.tight_layout()
plt.savefig("heatmap_svm_rbf.png", dpi=150)
plt.show()

# %% [markdown]
# ## 3) Comparação: SVM x k-NN x Regressão Logística
# Cada modelo também tem os hiperparâmetros ajustados com GridSearchCV
# (mesma validação cruzada), para a comparação ser justa.

# %% Comparação
def tune(estimator, grid_params):
    p = Pipeline([("scaler", StandardScaler()), ("clf", estimator)])
    g = GridSearchCV(p, grid_params, cv=cv, scoring="accuracy", n_jobs=-1)
    g.fit(X_tr, y_tr)
    return g

modelos = {
    "SVM (melhor do grid)": grid,
    "k-NN": tune(KNeighborsClassifier(), {"clf__n_neighbors": [3, 5, 7, 9, 11, 15],
                                         "clf__weights": ["uniform", "distance"]}),
    "Regressão Logística": tune(LogisticRegression(max_iter=5000, random_state=RS),
                                {"clf__C": [0.01, 0.1, 1, 10, 100]}),
}

linhas = []
for nome, g in modelos.items():
    pred = g.predict(X_te)
    linhas.append({
        "Modelo": nome,
        "Melhores parâmetros": {k.split("__")[1]: v for k, v in g.best_params_.items()},
        "Acurácia (CV)": round(g.best_score_, 4),
        "Acurácia (teste)": round(accuracy_score(y_te, pred), 4),
        "F1 (teste)": round(f1_score(y_te, pred), 4),
    })
comparativo = pd.DataFrame(linhas)
pd.set_option("display.max_colwidth", None, "display.width", 200)
print(comparativo.to_string(index=False))
comparativo.to_csv("tabela_comparativa.csv", index=False)

# %% Gráfico comparativo
fig, ax = plt.subplots(figsize=(7, 4))
x = np.arange(len(comparativo)); w = 0.35
ax.bar(x - w/2, comparativo["Acurácia (CV)"], w, label="Validação cruzada")
ax.bar(x + w/2, comparativo["Acurácia (teste)"], w, label="Teste")
ax.set_xticks(x); ax.set_xticklabels(comparativo["Modelo"], rotation=10)
ax.set_ylim(0.9, 1.0); ax.set_ylabel("Acurácia"); ax.legend()
ax.set_title("Comparação de modelos (Breast Cancer)")
plt.tight_layout(); plt.savefig("comparacao_modelos.png", dpi=150); plt.show()

# %% [markdown]
# ### Comentário para o relatório (ajuste com seus números reais)
# - O GridSearchCV testou kernels, C e gamma com validação cruzada de 5 folds.
# - O heatmap mostra que gamma muito alto causa overfitting e gamma/C muito baixos causam underfitting.
# - Com dados normalizados, SVM, k-NN e regressão logística ficam próximos neste dataset
#   (que é quase linearmente separável); a diferença é pequena e pode estar dentro da variação da validação cruzada.
