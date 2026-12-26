import random
import sys
import time
import termios
import tty
from pathlib import Path

import cv2
import mediapipe as mp
from huggingface_hub import hf_hub_download
from mediapipe.tasks.python import BaseOptions, vision

from voice import LINES, SOUNDS, make_sounds, play


CAMERA_ID = 0

# ジェスチャーとじゃんけんの手の対応
HANDS = {
    "Closed_Fist": "グー",
    "Victory": "チョキ",
    "Open_Palm": "パー"
}

# 勝敗の対応
BEATS = {
    "グー": "チョキ",
    "チョキ": "パー",
    "パー": "グー"
}


# 勝敗判定
def judge(user, pc):

    if user == pc:
        return "aiko"

    if BEATS[user] == pc:
        return "win"

    return "lose"


# ジェスチャー認識モデルの取得
def get_model():

    path = Path(__file__).with_name("gesture_recognizer.task")

    if path.is_file():
        return str(path)

    return hf_hub_download(
        repo_id="litert-community/MediaPipe-GestureRecognizer",
        filename="gesture_recognizer.task"
    )


# カメラから手を認識する
def read_hand(camera, recognizer):

    start = time.monotonic()
    previous = None
    count = 0
    last_ms = -1

    while time.monotonic() - start < 8:

        ok, frame = camera.read()

        if not ok:
            raise RuntimeError("カメラ映像を取得できません。")

        # 古いフレームを読み飛ばす
        if time.monotonic() - start < 0.3:
            continue

        # BGRからRGBに変換
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # MediaPipe用の画像を作成
        image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        # タイムスタンプの生成
        timestamp_ms = int(time.monotonic() * 1000)

        if timestamp_ms <= last_ms:
            timestamp_ms = last_ms + 1

        last_ms = timestamp_ms

        # ジェスチャー認識
        result = recognizer.recognize_for_video(
            image,
            timestamp_ms
        )

        hand = None

        if result.gestures and result.gestures[0]:

            top = result.gestures[0][0]

            # 認識スコアが0.5以上の場合
            if top.score >= 0.5:
                hand = HANDS.get(top.category_name)

        # 同じ手を連続で認識した回数を数える
        if hand is None:
            count = 0

        elif hand == previous:
            count += 1

        else:
            count = 1

        previous = hand

        # 5回連続で同じ手を認識したら確定
        if count >= 5:
            return hand

    return None


# EnterキーとQキーの入力を待つ
def wait_for_key():

    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)

    try:
        tty.setcbreak(fd)

        while True:

            key = sys.stdin.read(1)

            # Enterキーで開始
            if key in ("\r", "\n"):
                return True

            # Qキーで終了
            if key.lower() == "q":
                return False

    finally:
        termios.tcsetattr(
            fd,
            termios.TCSADRAIN,
            old_settings
        )


# じゃんけんゲーム本体
def play_game(camera, recognizer):

    round_number = 0

    print("じゃんけんゲーム")
    print("カメラに向かって片手を出してください。")

    while True:

        print("\nEnter：開始　Q：終了")

        if not wait_for_key():
            print("ゲームを終了します。")
            break

        # 対戦回数を1増やす
        round_number += 1

        # あいこの回数をリセット
        draws = 0

        print(f"\n===== 第{round_number}回 =====")

        while True:

            # PCの手をランダムに決定
            pc = random.choice(list(BEATS))

            # あいこの回数によって音声を変更
            if draws == 0:
                cue = "janken"
            else:
                cue = "aiko"

            # あいこが続くほど音声を速くする
            speed = 1.0 + min(draws, 5) * 0.2

            print(LINES[cue])
            play(cue, speed)

            # ユーザーの手を取得
            user = read_hand(camera, recognizer)

            # 認識できなかった場合は再認識
            while user is None:

                print("手を認識できませんでした。")
                print("もう一度手を出してください。")

                user = read_hand(camera, recognizer)

            # お互いの手を表示
            print(f"あなた：{user}")
            print(f"PC：{pc}")

            # 勝敗判定
            result = judge(user, pc)

            # あいこの場合は同じ回で再戦
            if result == "aiko":

                draws += 1

                print("あいこ！")

                time.sleep(1.2)

                continue

            # 勝敗結果の表示と音声再生
            print(LINES[result])
            play(result)

            # 勝敗が決まったら入力待ちに戻る
            break


# カメラの動作確認
def check_camera(camera, recognizer):

    for expected in BEATS:

        input(
            f"{expected}の確認です。"
            "Enterを押してから手を出してください。"
        )

        hand = read_hand(camera, recognizer)

        if hand is None:
            print("認識できませんでした。")
        else:
            print(f"判定結果：{hand}")


# メイン処理
def main():

    print("認識モデルを準備中です。")

    # GestureRecognizerの設定
    options = vision.GestureRecognizerOptions(
        base_options=BaseOptions(
            model_asset_path=get_model()
        ),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1
    )

    # カメラ確認モード
    check_only = "--check" in sys.argv

    # 音声ファイルが存在しない場合は作成
    if not check_only:

        if not all(
            (SOUNDS / f"{key}.wav").is_file()
            for key in LINES
        ):
            make_sounds()

    # ジェスチャー認識の開始
    with vision.GestureRecognizer.create_from_options(
        options
    ) as recognizer:

        # カメラを起動
        camera = cv2.VideoCapture(CAMERA_ID)

        try:

            if not camera.isOpened():
                raise RuntimeError(
                    "カメラを開けません。"
                    "カメラのアクセス許可を確認してください。"
                )

            if check_only:
                check_camera(camera, recognizer)

            else:
                play_game(camera, recognizer)

        finally:

            # カメラの終了
            camera.release()
            cv2.destroyAllWindows()


# プログラムの実行
if __name__ == "__main__":

    try:
        main()

    except KeyboardInterrupt:
        print("\nゲームを中断しました。")

    except (RuntimeError, OSError) as error:
        sys.exit(f"エラー：{error}")

