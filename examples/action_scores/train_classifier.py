import os

os.environ["KERAS_BACKEND"] = "jax"

import argparse

import numpy as np
import keras

import paz
from callbacks import ScalarActionScore, FeatureExtractor


class ImageSequence(keras.utils.PyDataset):
    def __init__(self, images, labels, batch_size):
        super().__init__()
        self.images = np.asarray(images, "float32") / 255.0
        self.labels = keras.utils.to_categorical(labels, 10)
        self.batch_size = batch_size

    def __len__(self):
        return len(self.images) // self.batch_size

    def __getitem__(self, index):
        chunk = slice(index * self.batch_size, (index + 1) * self.batch_size)
        return self.images[chunk], self.labels[chunk]


def find_feature_layer(model):
    names = [layer.name for layer in model.layers if is_add(layer)]
    return names[-1]


def is_add(layer):
    return isinstance(layer, keras.layers.Add)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CIFAR10 + action scores")
    parser.add_argument("--root", default="experiments")
    parser.add_argument("--batch_size", default=32, type=int)
    parser.add_argument("--epochs", default=30, type=int)
    args = parser.parse_args()
    os.makedirs(args.root, exist_ok=True)
    train_data, test_data = keras.datasets.cifar10.load_data()
    model = paz.models.MiniXception((32, 32, 3), 10)
    model.compile("adam", "categorical_crossentropy", metrics=["accuracy"])

    train = ImageSequence(*train_data, args.batch_size)
    test = ImageSequence(*test_data, args.batch_size)
    scores_path = os.path.join(args.root, "scores.hdf5")
    evaluators = [keras.losses.categorical_crossentropy]
    scores = ScalarActionScore(test, evaluators, args.epochs, scores_path)
    features_path = os.path.join(args.root, "features.hdf5")
    layer_name = find_feature_layer(model)
    features = FeatureExtractor(layer_name, test, features_path)
    log = keras.callbacks.CSVLogger(os.path.join(args.root, "log.csv"))
    plateau = keras.callbacks.ReduceLROnPlateau(patience=2)
    callbacks = [log, plateau, scores, features]
    kwargs = {"validation_data": test, "callbacks": callbacks}
    model.fit(train, epochs=args.epochs, **kwargs)
