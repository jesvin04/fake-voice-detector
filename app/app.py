
from flask import Flask, request, render_template, jsonify
import numpy as np
import librosa
from tensorflow.keras.models import load_model
import os


app = Flask(__name__)
MODEL_PATH = os.path.join( 'model', 'voice_lstm.h5')
model = load_model(MODEL_PATH)


def extract_mfcc_from_file(file_obj, sr=22050, duration=3, n_mfcc=40):
    # librosa.load can accept a file-like object but soundfile is usually required
    y, sr = librosa.load(file_obj, sr=sr, duration=duration)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    return np.mean(mfcc.T, axis=0)


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    if 'audio' not in request.files:
        return jsonify({'error': 'no file'}), 400
    f = request.files['audio']
    try:
        feats = extract_mfcc_from_file(f)
        feats = np.expand_dims(feats, axis=(0,1))
        pred = model.predict(feats)
        label = 'Real' if np.argmax(pred) == 1 else 'Fake'
        confidence = float(np.max(pred))
        return jsonify({'prediction': label, 'confidence': confidence})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)