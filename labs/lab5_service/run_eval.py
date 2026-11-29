import csv
import sys
from pathlib import Path

import pandas as pd

from tts_pipeline import TTSPipeline, SIL

N = 10                                  
csv_path = sys.argv[1]
out_dir = Path('audio')
out_dir.mkdir(exist_ok=True)

df = pd.read_csv(csv_path, sep='|', quoting=csv.QUOTE_NONE, dtype=str,
                 keep_default_na=False)

p = TTSPipeline('model_gt')
p('Прогрев.')              

rows, log = [], []
for _, r in df.head(N).iterrows():
    text = r['text']
    try:
        wav, t = p(text)
        normalized = p.normalize(text)
        tokens = p.tokenize(normalized)
        with_pauses = p.insert_pauses(tokens)
        p.save(wav, out_dir / f"{r['id']}.wav")
        row = {'id': r['id'], 'n_chars': len(text), 'n_tokens': len(tokens),
               'n_pauses': with_pauses.count(SIL), 'audio_s': round(t.audio_seconds, 2)}
        row.update({f'{k}_ms': round(v * 1000, 1) for k, v in t.stages.items()})
        row.update({'total_ms': round(t.total * 1000, 1), 'rtf': round(t.rtf, 3),
                    'dropped': ' '.join(p.dropped)})
        rows.append(row)
        log.append(f"{r['id']}\n  text:       {text}\n  normalized: {normalized}\n"
                   f"  tokens:     {' '.join(with_pauses)}\n  dropped:    {p.dropped}\n")
    except Exception as exc:
        rows.append({'id': r['id'], 'n_chars': len(text), 'dropped': f'ERROR: {exc!r}'})
        log.append(f"{r['id']}\n  text: {text}\n  ERROR: {exc!r}\n")

table = pd.DataFrame(rows)
table.to_csv('timings.csv', index=False, encoding='utf-8')
Path('synth_log.txt').write_text('\n'.join(log), encoding='utf-8')
pd.set_option('display.width', 250)
print(table.to_string(index=False))
print()
print('\n'.join(log))