"""4つのかけ声を合成してWAVに保存する。再生時はマイクを使わない。"""

import wave
from pathlib import Path

import pyaudio

SOUNDS = Path(__file__).resolve().parent / "sounds"
LINES = {
    "janken": "じゃんけん、ぽん！",
    "aiko": "あいこでしょ！",
    "win": "あなたの勝ち！",
    "lose": "あなたの負け！",
}


def make_sounds():
    """日本語音声を作る。完成したWAVがあればゲームのたびに作る必要はない。"""
    import numpy as np
    import pyopenjtalk
    from pydub import AudioSegment, effects
    from pydub.silence import detect_leading_silence

    SOUNDS.mkdir(exist_ok=True)
    for name, text in LINES.items():
        samples, rate = pyopenjtalk.tts(text, speed=0.92)
        pcm = np.clip(samples, -32768, 32767).astype("<i2").tobytes()
        sound = AudioSegment(data=pcm, sample_width=2, frame_rate=rate, channels=1)

        # 前後の長い無音だけを短くして、発話中の「、」の間は残す。
        start = max(0, detect_leading_silence(sound) - 80)
        end = len(sound) - max(0, detect_leading_silence(sound.reverse()) - 120)
        sound = effects.normalize(sound[start:end], headroom=3)
        path = SOUNDS / f"{name}.wav"
        sound.export(str(path), format="wav").close()
        print(f"作成　{path.name}　{text}")


def play(name, speed=1.0):
    """授業の wave と PyAudio を使って、かけ声が終わるまで再生する。"""
    with wave.open(str(SOUNDS / f"{name}.wav"), "rb") as wav:
        rate = wav.getframerate()
        width = wav.getsampwidth()
        channels = wav.getnchannels()
        data = wav.readframes(wav.getnframes())

    # あいこが続いたら、同じ録音を短くして高い声で再生する。
    # 出力装置に渡すサンプリング周波数は元のままにする。
    if speed != 1.0:
        from pydub import AudioSegment

        fast = AudioSegment(data=data, sample_width=width, channels=channels,
                            frame_rate=round(rate * speed))
        data = fast.set_frame_rate(rate).raw_data

    player = pyaudio.PyAudio()
    try:
        stream = player.open(format=player.get_format_from_width(width),
                             channels=channels, rate=rate, output=True)
        try:
            stream.write(data)
            stream.stop_stream()
        finally:
            stream.close()
    finally:
        player.terminate()


if __name__ == "__main__":
    make_sounds()
    print("4つの音声を順番に再生します。")
    for key in LINES:
        play(key)
