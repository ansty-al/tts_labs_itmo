import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from tts_pipeline import TTSPipeline, SIL, strip_markup

csv_path = sys.argv[1] if len(sys.argv) > 1 else 'data/evaluation_text_pause.csv'
out_dir = Path('audio')
out_dir.mkdir(exist_ok=True)

df = pd.read_csv(csv_path, sep='|', quoting=csv.QUOTE_NONE, dtype=str,
                 keep_default_na=False)

p = TTSPipeline('model_gt')
p('Прогрев.')


def pause_positions(tokens_with_sil):
    """Индексы слов, после которых стоит <SIL>."""
    positions, n_words = [], 0
    for token in tokens_with_sil:
        if token == SIL:
            positions.append(n_words - 1)
        else:
            n_words += 1
    return positions


wavs, positions = {}, {}
for _, r in df.iterrows():
    text = r['text']
    clean, requests = strip_markup(text)
    tokens = p.tokenize(p.normalize(clean))
    with_sil = p.insert_pauses(tokens, requests)
    wav, t = p(text, markup=True)
    num = int(r['id'].split('_')[-1])
    wavs[num] = wav
    positions[num] = pause_positions(with_sil)
    p.save(wav, out_dir / f"{r['id']}.wav")
    print(f"{r['id']} | {text}")
    print(f"   requests: {requests}")
    print(f"   tokens:   {' '.join(with_sil)}")
    print(f"   SIL after word index: {positions[num]} | audio {t.audio_seconds:.2f} s\n")

for a, b in [(4, 2), (5, 3)]:
    if a in wavs and b in wavs:
        same_pos = positions[a] == positions[b]
        same_len = len(wavs[a]) == len(wavs[b])
        diff = float(np.max(np.abs(wavs[a] - wavs[b]))) if same_len else float('nan')
        print(f'p_{a} vs p_{b}: pauses identical = {same_pos}, '
              f'same length = {same_len}, max |diff| = {diff:.2e}')