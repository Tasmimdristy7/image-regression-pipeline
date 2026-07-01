import numpy as np
from PIL import Image


def generate_circle_image(size, radius, intensity=200):
    """Generate a grayscale image with a centered circle and return the image array."""
    image = np.zeros((size, size), dtype=np.uint8)
    center = (size - 1) / 2.0
    y, x = np.indices(image.shape)
    distance = np.sqrt((x - center) ** 2 + (y - center) ** 2)
    image[distance <= radius] = intensity
    return image


def create_dataset(n_samples=250, size=64, noise_level=0.0, random_state=42):
    """Create a synthetic regression dataset from circle images."""
    rng = np.random.default_rng(random_state)
    samples = []
    targets = []
    for _ in range(n_samples):
        radius = rng.uniform(size * 0.1, size * 0.45)
        image = generate_circle_image(size=size, radius=radius)
        if noise_level > 0:
            image = corrupt_image_noise(image, sigma=noise_level, random_state=rng)
        samples.append(image)
        targets.append(radius)
    return np.stack(samples), np.asarray(targets, dtype=float)


def corrupt_image_noise(image, sigma=15.0, random_state=None):
    """Add Gaussian noise to an image. Returns a new uint8 array."""
    rng = np.random.default_rng(random_state)
    noisy = image.astype(np.float32) + rng.normal(scale=sigma, size=image.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def corrupt_image_occlusion(image, occlusion_fraction=0.2, random_state=None):
    """Overlay a square occlusion on the image."""
    rng = np.random.default_rng(random_state)
    occluded = image.copy().astype(np.uint8)
    h, w = occluded.shape
    block_size = int(min(h, w) * occlusion_fraction)
    y0 = rng.integers(0, h - block_size + 1)
    x0 = rng.integers(0, w - block_size + 1)
    occluded[y0 : y0 + block_size, x0 : x0 + block_size] = 0
    return occluded


def image_to_pil(image_array):
    """Convert a NumPy grayscale image to a PIL Image."""
    return Image.fromarray(image_array.astype(np.uint8), mode="L")
