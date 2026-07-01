import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from scipy import ndimage


class ImageFeatureExtractor(BaseEstimator, TransformerMixin):
    """Extract stable handcrafted features from grayscale images."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = np.asarray(X)
        features = [self._extract(image) for image in X]
        return np.stack(features)

    def _extract(self, image):
        image = np.asarray(image, dtype=np.float32)
        mean = float(np.mean(image))
        std = float(np.std(image))
        sobel_x = ndimage.sobel(image, axis=1, mode="reflect")
        sobel_y = ndimage.sobel(image, axis=0, mode="reflect")
        gradient_magnitude = np.mean(np.hypot(sobel_x, sobel_y))
        center_mass = np.array(ndimage.center_of_mass(image), dtype=float)
        center_distance = float(np.linalg.norm(center_mass - np.array(image.shape) / 2.0))
        return np.array([mean, std, gradient_magnitude, center_mass[0], center_mass[1], center_distance], dtype=float)
