import os
import json
import threading
import datetime
import numpy as np
from flask import Flask, render_template, request, jsonify

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import f1_score, precision_score, recall_score, confusion_matrix

app = Flask(__name__)

VOCAB_SIZE = 10000
MAX_LEN = 200
TRAIN_SAMPLES = 20000
TEST_SAMPLES = 5000

state = {
    'trained': False,
    'training': False,
    'model_simple': None,
    'model_deep': None,
    'word_index': None,
    'results': None,
    'error': None,
    'history': []
}


def pad(sequences, maxlen):
    out = np.zeros((len(sequences), maxlen), dtype=np.int32)
    for i, seq in enumerate(sequences):
        trunc = seq[-maxlen:]
        out[i, maxlen - len(trunc):] = trunc
    return out


def build_simple():
    m = keras.Sequential([
        keras.layers.Embedding(VOCAB_SIZE, 16, input_length=MAX_LEN),
        keras.layers.GlobalAveragePooling1D(),
        keras.layers.Dense(16, activation='relu'),
        keras.layers.Dense(1, activation='sigmoid')
    ], name='MLP_Simple')
    m.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return m


def build_deep():
    m = keras.Sequential([
        keras.layers.Embedding(VOCAB_SIZE, 32, input_length=MAX_LEN),
        keras.layers.GlobalAveragePooling1D(),
        keras.layers.Dense(64, activation='relu'),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(32, activation='relu'),
        keras.layers.Dense(1, activation='sigmoid')
    ], name='MLP_Profundo')
    m.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return m


def metrics_for(y_true, y_pred):
    return {
        'accuracy': float(np.mean(y_pred == y_true)),
        'f1': float(f1_score(y_true, y_pred, zero_division=0)),
        'precision': float(precision_score(y_true, y_pred, zero_division=0)),
        'recall': float(recall_score(y_true, y_pred, zero_division=0)),
        'cm': confusion_matrix(y_true, y_pred).tolist()
    }


def do_train(epochs):
    try:
        state['error'] = None
        (x_tr, y_tr), (x_te, y_te) = keras.datasets.imdb.load_data(num_words=VOCAB_SIZE)
        wi = keras.datasets.imdb.get_word_index()
        state['word_index'] = wi

        x_tr = pad(x_tr[:TRAIN_SAMPLES], MAX_LEN)
        x_te = pad(x_te[:TEST_SAMPLES], MAX_LEN)
        y_tr = y_tr[:TRAIN_SAMPLES]
        y_te = y_te[:TEST_SAMPLES]

        ms = build_simple()
        hs = ms.fit(x_tr, y_tr, epochs=epochs, batch_size=128,
                    validation_split=0.1, verbose=0)
        state['model_simple'] = ms

        md = build_deep()
        hd = md.fit(x_tr, y_tr, epochs=epochs, batch_size=128,
                    validation_split=0.1, verbose=0)
        state['model_deep'] = md

        ps = (ms.predict(x_te, verbose=0) > 0.5).astype(int).flatten()
        pd_ = (md.predict(x_te, verbose=0) > 0.5).astype(int).flatten()

        state['results'] = {
            'simple': {
                'history': {
                    'acc': [float(v) for v in hs.history['accuracy']],
                    'val_acc': [float(v) for v in hs.history['val_accuracy']],
                    'loss': [float(v) for v in hs.history['loss']],
                    'val_loss': [float(v) for v in hs.history['val_loss']],
                },
                'metrics': metrics_for(y_te, ps)
            },
            'deep': {
                'history': {
                    'acc': [float(v) for v in hd.history['accuracy']],
                    'val_acc': [float(v) for v in hd.history['val_accuracy']],
                    'loss': [float(v) for v in hd.history['loss']],
                    'val_loss': [float(v) for v in hd.history['val_loss']],
                },
                'metrics': metrics_for(y_te, pd_)
            }
        }
        state['trained'] = True
    except Exception as e:
        state['error'] = str(e)
    finally:
        state['training'] = False


@app.route('/nlp-sentimientos/')
@app.route('/nlp-sentimientos')
def index():
    return render_template('index.html')


@app.route('/nlp-sentimientos/train', methods=['POST'])
def train():
    if state['training']:
        return jsonify({'status': 'already_training'})
    data = request.json or {}
    epochs = max(2, min(15, int(data.get('epochs', 5))))
    state['training'] = True
    state['trained'] = False
    state['results'] = None
    t = threading.Thread(target=do_train, args=(epochs,), daemon=True)
    t.start()
    return jsonify({'status': 'started'})


@app.route('/nlp-sentimientos/train-status')
def train_status():
    if state['training']:
        return jsonify({'status': 'training'})
    if state['error']:
        return jsonify({'status': 'error', 'error': state['error']})
    if state['trained'] and state['results']:
        return jsonify({'status': 'done', 'results': state['results']})
    return jsonify({'status': 'idle'})


@app.route('/nlp-sentimientos/predict', methods=['POST'])
def predict():
    if not state['trained']:
        return jsonify({'error': 'Entrena los modelos primero'}), 400

    text = (request.json or {}).get('text', '').strip()
    if not text:
        return jsonify({'error': 'Texto vacío'}), 400

    wi = state['word_index']
    wi_off = {k: v + 3 for k, v in wi.items()}

    words = text.lower().split()
    seq = [min(wi_off.get(w, 2), VOCAB_SIZE - 1) for w in words]

    def to_padded(s):
        a = np.zeros((1, MAX_LEN), dtype=np.int32)
        t = s[-MAX_LEN:]
        a[0, MAX_LEN - len(t):] = t
        return a

    padded = to_padded(seq)
    ms = state['model_simple']
    md = state['model_deep']

    pred_s = float(ms.predict(padded, verbose=0)[0][0])
    pred_d = float(md.predict(padded, verbose=0)[0][0])

    word_scores = []
    limit = min(len(words), 40)
    for i in range(limit):
        s2 = seq.copy()
        s2[i] = 2
        p_abl = float(md.predict(to_padded(s2), verbose=0)[0][0])
        delta = pred_d - p_abl
        word_scores.append({
            'word': words[i],
            'score': abs(delta),
            'delta': delta
        })

    entry = {
        'text': text[:300],
        'simple': {
            'label': 'POSITIVO' if pred_s > 0.5 else 'NEGATIVO',
            'confidence': pred_s if pred_s > 0.5 else 1 - pred_s,
            'raw': pred_s
        },
        'deep': {
            'label': 'POSITIVO' if pred_d > 0.5 else 'NEGATIVO',
            'confidence': pred_d if pred_d > 0.5 else 1 - pred_d,
            'raw': pred_d
        },
        'words': word_scores,
        'timestamp': datetime.datetime.now().strftime('%H:%M:%S')
    }
    state['history'].insert(0, entry)
    state['history'] = state['history'][:20]

    return jsonify(entry)


@app.route('/nlp-sentimientos/history')
def get_history():
    return jsonify(state['history'])


@app.route('/nlp-sentimientos/history', methods=['DELETE'])
def clear_history():
    state['history'] = []
    return jsonify({'ok': True})


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=3003, debug=False, threaded=True)