
import os
import librosa
import numpy as np
import pandas as pd

DATA_DIR = 'data'
OUT_CSV = 'features/features.csv'

def extract_mfcc(file_path, sr=22050, duration=3, n_mfcc=40):
    y, sr = librosa.load(file_path, sr=sr, duration=duration)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    return np.mean(mfcc.T, axis=0)


if __name__ == '__main__':
    rows = []
    labels = []
    
    for label in ['REAL', 'FAKE']:
        folder = os.path.join(DATA_DIR, label)
        
        for fname in os.listdir(folder):
            if not fname.lower().endswith(('.wav', '.mp3')):
                continue
            
            path = os.path.join(folder, fname)
            
            try:
                feats = extract_mfcc(path)
                rows.append(feats)
                labels.append(1 if label == 'REAL' else 0)
            except Exception as e:
                print('skip', path, e)
    
    df = pd.DataFrame(rows)
    df['label'] = labels
    os.makedirs('features', exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    print('Saved features to', OUT_CSV)