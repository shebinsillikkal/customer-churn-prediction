"""
Customer Churn Prediction Model
Author: Shebin S Illikkal | Shebinsillikkal@gmail.com
"""
import tensorflow as tf
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, recall_score
import joblib

class ChurnPredictor:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.threshold = 0.35  # Lower threshold to maximise recall

    def build_model(self, input_dim: int) -> tf.keras.Model:
        model = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(input_dim,)),
            tf.keras.layers.Dense(256, activation='relu'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.4),
            tf.keras.layers.Dense(128, activation='relu'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(64, activation='relu'),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(1, activation='sigmoid')
        ])
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
            loss=tf.keras.losses.BinaryFocalCrossentropy(gamma=2.0),
            metrics=['accuracy', tf.keras.metrics.Recall(name='recall'),
                     tf.keras.metrics.Precision(name='precision')]
        )
        return model

    def train(self, df: pd.DataFrame, target_col: str = 'churned'):
        feature_cols = [c for c in df.columns if c != target_col]
        X = self.scaler.fit_transform(df[feature_cols])
        y = df[target_col].values
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
        self.model = self.build_model(X_train.shape[1])
        callbacks = [
            tf.keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(patience=5, factor=0.5)
        ]
        # Class weights to handle imbalance — churn is usually 5-15% of users
        neg, pos = np.bincount(y_train)
        class_weight = {0: 1.0, 1: neg / pos}
        self.model.fit(X_train, y_train, epochs=100, batch_size=256,
                       validation_split=0.2, callbacks=callbacks,
                       class_weight=class_weight, verbose=1)
        # Evaluate
        probs = self.model.predict(X_test).flatten()
        preds = (probs >= self.threshold).astype(int)
        recall = recall_score(y_test, preds)
        print(f"\nRecall: {recall:.3f}")
        print(classification_report(y_test, preds, target_names=['Retained','Churned']))
        return recall

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        X = self.scaler.transform(df)
        return self.model.predict(X).flatten()

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(df) >= self.threshold).astype(int)

    def save(self, path: str):
        self.model.save(f"{path}/model")
        joblib.dump(self.scaler, f"{path}/scaler.pkl")
        print(f"Model saved to {path}")
