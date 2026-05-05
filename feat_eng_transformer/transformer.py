import numpy as np
import pywt

from sklearn.base import BaseEstimator, TransformerMixin


class FeatureEngineeringTransformer(BaseEstimator, TransformerMixin):

    VALID_GROUPS = {
        "statistical",
        "energy",
        "variation",
        "moments",
        "fft",
        "wavelet",
        "segments",
        "autocorr",
    }

    def __init__(
        self,
        wavelet="haar",
        level=3,
        n_segments=4,
        groups=None
    ):
        self.wavelet = wavelet
        self.level = level
        self.n_segments = n_segments
        self.groups = groups or list(self.VALID_GROUPS)

    def fit(self, X, y=None):
        X = np.asarray(X)

        if len(X) == 0:
            raise ValueError("Empty input")

        # valida grupos
        invalid = set(self.groups) - self.VALID_GROUPS
        if invalid:
            raise ValueError(f"Invalid groups: {invalid}")

        # valida tamanho dos sinais
        lengths = [len(x) for x in X]
        if len(set(lengths)) != 1:
            raise ValueError("All signals must have the same length")

        # gera nomes das features
        self.feature_names_ = self._generate_feature_names(X[0])

        return self

    def transform(self, X):
        X = np.asarray(X)
        features = []

        for sinal in X:
            feat = []

            if "statistical" in self.groups:
                feat.extend(self._statistical(sinal))

            if "energy" in self.groups:
                feat.extend(self._energy(sinal))

            if "variation" in self.groups:
                feat.extend(self._variation(sinal))

            if "moments" in self.groups:
                feat.extend(self._moments(sinal))

            if "fft" in self.groups:
                feat.extend(self._fft(sinal))

            if "wavelet" in self.groups:
                feat.extend(self._wavelet(sinal))

            if "segments" in self.groups:
                feat.extend(self._segments(sinal))

            if "autocorr" in self.groups:
                feat.extend(self._autocorr(sinal))

            features.append(feat)

        return np.array(features)

    def _statistical(self, x):
        return [
            np.mean(x),
            np.std(x),
            np.median(x),
            np.max(x),
            np.min(x),
            np.ptp(x),
            np.percentile(x, 25),
            np.percentile(x, 75),
        ]

    def _energy(self, x):
        return [
            np.sum(x**2),
            np.mean(x**2),
            np.sqrt(np.mean(x**2)),
        ]

    def _variation(self, x):
        mean_val = np.mean(x)
        return [
            np.sum(np.diff(np.sign(x - mean_val)) != 0),
            np.sum(np.abs(np.diff(x))),
            np.mean(np.abs(np.diff(x))),
        ]

    def _moments(self, x):
        std = np.std(x)
        if std > 0:
            skew = np.mean(((x - np.mean(x)) / std) ** 3)
            kurt = np.mean(((x - np.mean(x)) / std) ** 4) - 3
        else:
            skew, kurt = 0, 0
        return [skew, kurt]

    def _fft(self, x):
        fft = np.fft.fft(x)
        mag = np.abs(fft[:len(fft)//2])
        return [
            np.max(mag),
            np.argmax(mag),
            np.mean(mag),
            np.std(mag),
        ]

    def _wavelet(self, x):
        coeffs = pywt.wavedec(x, self.wavelet, level=self.level)
        feat = []

        for _, coef in enumerate(coeffs):
            coef = np.array(coef)
            energy = np.sum(coef**2) + 1e-12

            feat.extend([
                np.mean(coef),
                np.std(coef),
                energy,
                -np.sum((coef**2 / energy) * np.log(coef**2 / energy + 1e-12))
            ])

        return feat

    def _segments(self, x):
        feat = []
        seg_size = len(x) // self.n_segments

        for i in range(self.n_segments):
            start = i * seg_size
            end = start + seg_size if i < self.n_segments - 1 else len(x)
            seg = x[start:end]

            feat.extend([
                np.mean(seg),
                np.std(seg),
                np.max(seg),
            ])

        return feat

    def _autocorr(self, x):
        if len(x) > 1:
            ac = np.corrcoef(x[:-1], x[1:])[0, 1]
            return [ac if not np.isnan(ac) else 0]
        return [0]

    def _generate_feature_names(self, x):
        names = []

        if "statistical" in self.groups:
            names += [
                "mean", "std", "median", "max", "min",
                "ptp", "p25", "p75"
            ]

        if "energy" in self.groups:
            names += [
                "energy_total", "power_mean", "rms"
            ]

        if "variation" in self.groups:
            names += [
                "zero_crossings", "total_variation", "mean_variation"
            ]

        if "moments" in self.groups:
            names += [
                "skewness", "kurtosis"
            ]

        if "fft" in self.groups:
            names += [
                "fft_max", "fft_argmax", "fft_mean", "fft_std"
            ]

        if "wavelet" in self.groups:
            coeffs = pywt.wavedec(x, self.wavelet, level=self.level)
            for i in range(len(coeffs)):
                names += [
                    f"wavelet_L{i}_mean",
                    f"wavelet_L{i}_std",
                    f"wavelet_L{i}_energy",
                    f"wavelet_L{i}_entropy",
                ]

        if "segments" in self.groups:
            for i in range(self.n_segments):
                names += [
                    f"seg{i}_mean",
                    f"seg{i}_std",
                    f"seg{i}_max",
                ]

        if "autocorr" in self.groups:
            names += ["autocorr_lag1"]

        return names

    @property
    def feature_names(self):
        return getattr(self, "feature_names_", None)

    def get_feature_names_out(self):
        return np.array(self.feature_names_)