
import os, time, random
import numpy as np
from pathlib import Path
from tqdm import tqdm

# TensorFlow / Keras
import tensorflow as tf
from tensorflow.keras import layers, models

# MIT DL utils (provides ABC data + abc2wav tool)
import mitdeeplearning as mdl

# ---------------------------------------------------------------------
# Settings (keep small so it trains quickly in a live demo)
# ---------------------------------------------------------------------
EPOCHS = int(os.getenv("EPOCHS", "3"))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "32"))
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "128"))
RNN_UNITS = int(os.getenv("RNN_UNITS", "256"))
SEQ_LEN = int(os.getenv("SEQ_LEN", "100"))
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.8"))

OUT_DIR = Path(os.getenv("OUT_DIR", "/outputs"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------
# 1) Load ABC dataset from mitdeeplearning package
# ---------------------------------------------------------------------
songs = mdl.lab1.load_training_data()  # returns list of ABC song strings
text = "\n\n".join(songs)

vocab = sorted(set(text))
stoi = {ch: i for i, ch in enumerate(vocab)}
itos = {i: ch for ch, i in stoi.items()}

def encode(s): return np.array([stoi[c] for c in s], dtype=np.int32)
def decode(x): return "".join(itos[int(i)] for i in x)

# Build training examples / targets (char-level next-step prediction)
all_ids = encode(text)
num_examples = len(all_ids) - SEQ_LEN
inputs = np.stack([all_ids[i:i+SEQ_LEN] for i in range(num_examples)])
targets = np.stack([all_ids[i+1:i+SEQ_LEN+1] for i in range(num_examples)])

ds = tf.data.Dataset.from_tensor_slices((inputs, targets))
ds = ds.shuffle(8192).batch(BATCH_SIZE, drop_remainder=True).prefetch(tf.data.AUTOTUNE)

print(f"Dataset: {len(text):,} chars, vocab={len(vocab)}, sequences={len(inputs):,}")

# ---------------------------------------------------------------------
# 2) Define a tiny LSTM char model
# ---------------------------------------------------------------------
model = tf.keras.Sequential([
    layers.Embedding(len(vocab), EMBEDDING_DIM, batch_input_shape=[None, None]),
    layers.LSTM(RNN_UNITS, return_sequences=True),
    layers.Dense(len(vocab))
])

loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
model.compile(optimizer="adam", loss=loss_fn)
model.summary()

# ---------------------------------------------------------------------
# 3) Train (few epochs; suitable for live demo)
# ---------------------------------------------------------------------
history = model.fit(ds, epochs=EPOCHS)
model.save(OUT_DIR / "musicgen_model.keras")

# ---------------------------------------------------------------------
# 4) Sampling helper
# ---------------------------------------------------------------------
def sample(model, start_text="X:1\nT:Demo\nM:4/4\nL:1/8\nK:C\n", num_chars=800, temperature=TEMPERATURE):
    input_eval = tf.expand_dims(encode(start_text), 0)
    text_generated = []

    for _ in range(num_chars):
        logits = model(input_eval, training=False)[:, -1, :]
        logits = logits / temperature
        pred_id = tf.random.categorical(logits, num_samples=1)[-1,0].numpy()
        # append
        text_generated.append(pred_id)
        input_eval = tf.concat([input_eval, tf.expand_dims([pred_id], 0)], axis=1)

    return start_text + decode(text_generated)

# ---------------------------------------------------------------------
# 5) Generate ABC + convert to WAV using mitdeeplearning tools
# ---------------------------------------------------------------------
abc = sample(model)
abc_path = OUT_DIR / "generated.abc"
with open(abc_path, "w") as f:
    f.write(abc)

# Convert ABC -> WAV using mitdeeplearning helpers
basename = mdl.lab1.save_song_to_abc(abc, filename=str(OUT_DIR / "generated_tmp"))
_ = mdl.lab1.abc2wav(str(OUT_DIR / "generated_tmp.abc"))  # produces generated_tmp.wav next to it
wav_src = OUT_DIR / "generated_tmp.wav"
wav_dst = OUT_DIR / "generated.wav"
if wav_src.exists():
    wav_src.replace(wav_dst)

print(f"Done! Wrote: {abc_path} and {wav_dst if wav_dst.exists() else '(no wav)'}")
