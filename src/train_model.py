import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.utils import to_categorical


FEATURE_CSV = 'features/features.csv'
MODEL_OUT = 'model/voice_lstm.h5'


if __name__ == '__main__':
    df = pd.read_csv(FEATURE_CSV)
    X = df.drop('label', axis=1).values
    y = to_categorical(df['label'].values)
    X = np.expand_dims(X, axis=1)

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    model = Sequential([
    LSTM(128, input_shape=(X.shape[1], X.shape[2]), return_sequences=True),
    Dropout(0.3),
    LSTM(64),
    Dropout(0.3),
    Dense(32, activation='relu'),
    Dense(2, activation='softmax')
    ])

    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    history = model.fit(X_train, y_train, epochs=30, batch_size=16, validation_data=(X_val, y_val))


    import os
    os.makedirs('model', exist_ok=True)
    model.save(MODEL_OUT)
    print('Saved model to', MODEL_OUT)