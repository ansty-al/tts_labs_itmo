import sys

import numpy as np
import gradio as gr

from tts_pipeline import TTSPipeline, SAMPLE_RATE

MAX_CHARS = 3000

pipeline = TTSPipeline('model_gt')
pipeline('Прогрев.')


def synthesize(text: str, use_markup: bool):
    text = (text or '').strip()
    if not text:
        return None, 'Нечего синтезировать:( Введите что-нибудь на русском!'

    notes = []
    if len(text) > MAX_CHARS:
        text = text[:MAX_CHARS]
        notes.append(f'Текст длиннее {MAX_CHARS} символов, озвучено только начало!')

    try:
        wav, timings = pipeline(text, markup=use_markup)
    except Exception as exc:                       
        return None, f'Что-то сломалось: {exc!r}'

    if wav.size == 0:
        return None, 'Не вижу русских букв, без них не смогу('

    if pipeline.dropped:
        notes.append(f'Не озвучено или озвучено частично: {pipeline.dropped}')

    info = timings.report()
    if notes:
        info = '\n'.join(notes) + '\n\n' + info
    return (SAMPLE_RATE, np.clip(wav, -1.0, 1.0)), info


demo = gr.Interface(
    fn=synthesize,
    inputs=[
        gr.Textbox(lines=4, label='Текст'),
        gr.Checkbox(value=False, label='Использовать теги <pause type="normal|none">'),
    ],
    outputs=[
        gr.Audio(label='Аудио'),
        gr.Textbox(label='Время по этапам и RTF', lines=9),
    ],
    title='Поговорим?',
    flagging_mode='never'
)

if __name__ == '__main__':
    demo.launch(share='--share' in sys.argv)