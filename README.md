## 📦 Signal Feature Engineering Transformer

Um transformador compatível com o ecossistema do scikit-learn para extração avançada de features a partir de sinais 1D.

Este pacote fornece uma classe altamente configurável para engenharia de atributos em sinais, combinando estatísticas no domínio do tempo, frequência (FFT), wavelets e análise segmentada — tudo integrado diretamente em pipelines de machine learning.

---

## 🚀 Motivação

Em problemas envolvendo sinais (como detecção de falhas, séries temporais ou processamento de sinais elétricos), a qualidade das features é frequentemente mais importante do que o modelo em si.

Este projeto foi criado para:

* Evitar dependência de código local em pipelines serializados (`.pkl`)
* Permitir reutilização em diferentes projetos e ambientes
* Facilitar integração com pipelines do scikit-learn
* Oferecer flexibilidade total na escolha das features

---

## ✨ Funcionalidades

* 🔌 Totalmente compatível com `Pipeline` e `FeatureUnion`
* ⚙️ Configuração modular de features:

  * Estatísticas básicas
  * Energia
  * Variação
  * Momentos estatísticos
  * FFT (domínio da frequência)
  * Wavelets (via PyWavelets)
  * Segmentação do sinal
  * Autocorrelação
* 📊 Suporte a múltiplos níveis de wavelet
* 🧠 Controle fino sobre quais grupos de features usar
* 🏷️ `feature_names_out` disponível como atributo
* 📦 Instalável via `pip`
* 💾 Seguro para serialização com `pickle`, `joblib` ou `cloudpickle`

---

## 📥 Instalação

```bash
pip install signal-feature-engineering
```

Ou diretamente do GitHub:

```bash
pip install git+https://github.com/seu-usuario/signal-feature-engineering.git
```

---

## 🧪 Exemplo de uso

```python
from signal_feature_engineering import FeatureEngineeringTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

pipeline = Pipeline([
    ("features", FeatureEngineeringTransformer(
        wavelet="db4",
        level=3,
        use_statistical=True,
        use_fft=True,
        use_wavelet=True,
        use_segments=True
    )),
    ("scaler", StandardScaler())
])

X_transformed = pipeline.fit_transform(X)
print(pipeline.named_steps["features"].feature_names_out)
```

---

## ⚙️ Parâmetros principais

| Parâmetro         | Descrição                         |
| ----------------- | --------------------------------- |
| `wavelet`         | Tipo de wavelet (ex: `"db4"`)     |
| `level`           | Número de níveis da decomposição  |
| `use_statistical` | Estatísticas básicas              |
| `use_energy`      | Features de energia               |
| `use_variation`   | Variações do sinal                |
| `use_moments`     | Skewness e kurtosis               |
| `use_fft`         | Features no domínio da frequência |
| `use_wavelet`     | Features wavelet                  |
| `use_segments`    | Features por segmento             |
| `use_autocorr`    | Autocorrelação                    |

---

## 📌 Casos de uso

* ⚡ Detecção de falhas em sistemas elétricos
* 📡 Processamento de sinais
* 📈 Séries temporais
* 🤖 Machine learning em dados físicos

---

## 🎯 Objetivo do projeto

Tornar pipelines de ML **portáveis, reprodutíveis e independentes de código local**, eliminando problemas comuns de serialização em produção.

---

## 📄 Licença

MIT

