"""Online 3-D augmentations used by MUGAT-KD training."""

import numbers
import random

import cv2
import numpy as np


AUGMENTATION_PROBABILITY = 0.5


class Compose:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, image):
        for transform in self.transforms:
            image = transform(image)
        return image


class RandomHorizontalFlip:
    def __call__(self, image):
        if random.random() < AUGMENTATION_PROBABILITY:
            return np.asarray(image[:, :, ::-1])
        return image


class RandomZFlip:
    def __call__(self, image):
        if random.random() < AUGMENTATION_PROBABILITY:
            return np.asarray(image[::-1, :, :])
        return image


class RandomYFlip:
    def __call__(self, image):
        if random.random() < AUGMENTATION_PROBABILITY:
            return np.asarray(image[:, ::-1, :])
        return image


class RandomCrop:
    def __init__(self, size, padding=0):
        if isinstance(size, numbers.Number):
            self.size = (int(size), int(size), int(size))
        else:
            self.size = tuple(int(value) for value in size)
        self.padding = padding

    def __call__(self, image):
        if random.random() >= AUGMENTATION_PROBABILITY:
            return image

        if isinstance(self.padding, (list, tuple, np.ndarray)):
            padding = int(random.choice(self.padding))
        else:
            padding = int(self.padding)

        if padding > 0:
            offset = padding // 2
            padded = np.zeros(
                tuple(dimension + offset for dimension in image.shape),
                dtype=image.dtype,
            )
            padded[
                offset:offset + image.shape[0],
                offset:offset + image.shape[1],
                offset:offset + image.shape[2],
            ] = image
            image = padded

        width, height, depth = image.shape
        target_width, target_height, target_depth = self.size
        if image.shape == self.size:
            return image

        x_start = random.randint(0, width - target_width)
        y_start = random.randint(0, height - target_height)
        z_start = random.randint(0, depth - target_depth)
        return np.asarray(
            image[
                x_start:x_start + target_width,
                y_start:y_start + target_height,
                z_start:z_start + target_depth,
            ]
        )


class SagittalSection:
    def __call__(self, image):
        if random.random() < AUGMENTATION_PROBABILITY:
            return image.swapaxes(0, 1)
        return image


class TransverseSection:
    def __call__(self, image):
        if random.random() < AUGMENTATION_PROBABILITY:
            return image.swapaxes(0, 2)
        return image


class RandomRotation:
    def __init__(self, angle):
        self.angle = angle

    def __call__(self, image):
        if random.random() >= AUGMENTATION_PROBABILITY:
            return image

        if isinstance(self.angle, (list, tuple, np.ndarray)):
            angle = random.choice(self.angle)
        else:
            angle = self.angle

        for slice_index in range(image.shape[0]):
            slice_image = (image[slice_index] * 255).astype(np.uint8)
            height, width = slice_image.shape
            center = (width // 2, height // 2)
            matrix = cv2.getRotationMatrix2D(center, -angle, 1.0)
            rotated = cv2.warpAffine(slice_image, matrix, (width, height))
            image[slice_index] = (rotated / 255).astype(np.float32)
        return image
