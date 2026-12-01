# -*- coding: utf-8 -*-
"""
과적합 실험 E1~E4 (계획: ../docs/overfit-experiment-plan.md).

모든 실험은 같은 모델·optimizer·epoch으로 돌리고, 데이터만 바꾼다.
epoch마다 학습/테스트 정확도와 loss를 results/<실험이름>.csv에 저장한다.

실행 (프로젝트 루트에서):
    python experiments/overfit.py            # E1~E4 전부
    python experiments/overfit.py E2 E3      # 고른 실험만
    python experiments/overfit.py E1 --epochs 3   # 짧게 동작 확인
"""

import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)  # load_mnist가 data/ 상대 경로를 쓰므로 루트에서 실행되게 맞춘다

from data import load_mnist
from losses import SoftmaxWithLoss
from network import TwoLayerNet
from optimizers import SGD
from training import evaluate, train

# 고정 조건 (계획 2절). 실험마다 바뀌는 것은 데이터뿐이다.
HIDDEN_SIZE = 128
LEARNING_RATE = 0.1
BATCH_SIZE = 128
EPOCHS = 100
WEIGHT_SEED = 0
SUBSET_SEED = 0
SIGN_TRAIN_SIZE = 27455


def load_sign_mnist(path):
    """수화 MNIST CSV를 읽어 MNIST와 같은 형태((N,784), 0~1 float32 / (N,) int)로 반환한다."""
    data = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float32)
    y = data[:, 0].astype(np.int64)
    x = data[:, 1:] / 255.0
    return x, y


def take_mnist_subset(x, y, size):
    """MNIST 학습 데이터에서 SUBSET_SEED로 size장을 무작위로 뽑는다. 실험마다 같은 장이 뽑힌다."""
    rng = np.random.default_rng(SUBSET_SEED)
    index = rng.choice(len(x), size=size, replace=False)
    return x[index], y[index]


def load_experiment_data(name):
    """실험 이름(E1~E4)에 맞는 (학습 x, 학습 y, 테스트 x, 테스트 y, 클래스 수)를 반환한다."""
    if name == "E3":
        x_train, y_train = load_sign_mnist("data/sign_mnist_train.csv")
        x_test, y_test = load_sign_mnist("data/sign_mnist_valid.csv")
        return x_train, y_train, x_test, y_test, 24

    (x_train, y_train), (x_test, y_test) = load_mnist()
    if name == "E2":
        x_train, y_train = take_mnist_subset(x_train, y_train, SIGN_TRAIN_SIZE)
    elif name == "E4":
        x_train, y_train = take_mnist_subset(x_train, y_train, 10000)
    return x_train, y_train, x_test, y_test, 10


def measure_test(model, x, y):
    """테스트 데이터의 정확도, 전체 loss, 맞힌/틀린 사진별 평균 loss, 오답 확신도를 계산한다."""
    logits = model.predict(x)
    shifted = logits - logits.max(axis=1, keepdims=True)
    prob = np.exp(shifted) / np.exp(shifted).sum(axis=1, keepdims=True)

    p_true = np.clip(prob[np.arange(len(y)), y], 1e-7, 1.0)
    loss_each = -np.log(p_true)                 # 사진별 loss (SoftmaxWithLoss와 같은 식, 평균 전)
    correct = prob.argmax(axis=1) == y          # 사진별로 맞혔는지

    test_acc = float(correct.mean() * 100)
    test_loss = float(loss_each.mean())
    loss_correct = float(loss_each[correct].mean())
    loss_wrong = float(loss_each[~correct].mean())
    wrong_conf = float(prob[~correct].max(axis=1).mean())  # 틀린 사진에서 고른 오답의 확률 평균
    return test_acc, test_loss, loss_correct, loss_wrong, wrong_conf


def run_experiment(name, epochs):
    """실험 하나를 돌리고 epoch마다 지표를 results/<name>.csv에 저장한다."""
    x_train, y_train, x_test, y_test, num_classes = load_experiment_data(name)
    print(f"[{name}] train {x_train.shape}  test {x_test.shape}  classes {num_classes}")

    model = TwoLayerNet(hidden_size=HIDDEN_SIZE, output_size=num_classes, seed=WEIGHT_SEED)
    criterion = SoftmaxWithLoss()
    optimizer = SGD(lr=LEARNING_RATE)

    os.makedirs("results", exist_ok=True)
    out_path = Path("results") / f"{name}.csv"
    start = time.time()

    with open(out_path, "w", encoding="utf-8") as f:
        # 새 열은 맨 뒤에 붙인다. 기존 열 순서를 유지해야 그래프 노트북을 고치지 않아도 된다.
        f.write("epoch,train_loss,train_acc,test_acc,test_loss,gap,"
                "test_loss_correct,test_loss_wrong,wrong_conf\n")
        for epoch in range(1, epochs + 1):
            # train()을 1 epoch씩 불러야 epoch마다 정확도를 잴 수 있다. 섞는 순서는 seed=epoch.
            train_loss = train(model, criterion, optimizer, x_train, y_train,
                               epochs=1, batch_size=BATCH_SIZE, seed=epoch, verbose=False)[0]
            train_acc, _ = evaluate(model, x_train, y_train)
            test_acc, test_loss, loss_correct, loss_wrong, wrong_conf = measure_test(model, x_test, y_test)
            gap = train_acc - test_acc

            f.write(f"{epoch},{train_loss:.6f},{train_acc:.4f},{test_acc:.4f},{test_loss:.6f},{gap:.4f},"
                    f"{loss_correct:.6f},{loss_wrong:.6f},{wrong_conf:.4f}\n")
            f.flush()  # 중간에 멈춰도 그때까지의 기록은 남게 한다
            print(f"[{name}] {epoch:3d}  loss {train_loss:.4f}  train {train_acc:6.2f}%  "
                  f"test {test_acc:6.2f}%  test_loss {test_loss:.4f}  gap {gap:5.2f}  "
                  f"wrong_loss {loss_wrong:.3f}  wrong_conf {wrong_conf:.3f}  "
                  f"({time.time() - start:.0f}s)")

    print(f"[{name}] 저장: {out_path}")


def main():
    """명령줄 인자로 실험 이름과 epoch 수를 받아 실험을 차례로 돌린다."""
    args = sys.argv[1:]
    epochs = EPOCHS
    if "--epochs" in args:
        i = args.index("--epochs")
        epochs = int(args[i + 1])
        del args[i:i + 2]

    names = args or ["E1", "E2", "E3", "E4"]
    for name in names:
        if name not in ("E1", "E2", "E3", "E4"):
            raise SystemExit(f"알 수 없는 실험 이름: {name} (E1~E4 중에서 고르세요)")
    for name in names:
        run_experiment(name, epochs)


if __name__ == "__main__":
    main()
