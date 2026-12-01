# REPORT - NumPy 신경망으로 손글씨 숫자 인식

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성하세요.

<!-- 초안 표시: (작성)은 팀원이 직접 채울 칸이다. 제출 전에 이 주석과 (작성)을 지운다. -->

## 0. 팀 정보

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
| --- | --- | --- | --- |
| (작성) | 9조 | (작성) | 핵심 함수를 각자 구현하고, 개인 브랜치에서 PR을 올린 뒤 리뷰를 거쳐 main에 병합했다. (작성: 실제 방식 확인) |

## 1. 전체 학습 흐름

실제 실행한 batch의 shape (B = 128, H = 128):

```text
x_batch                       (128, 784)
-> Affine 1                   (128, 128)
-> ReLU                       (128, 128)
-> Affine 2 / logits          (128, 10)
-> SoftmaxWithLoss            scalar

loss
-> dlogits                    (128, 10)
-> Affine 2 backward          dW2 (128, 10) / db2 (10,) / dx (128, 128)
-> ReLU backward              (128, 128)
-> Affine 1 backward          dW1 (784, 128) / db1 (128,) / dx (128, 784)
-> optimizer update
```

`Forward -> Loss -> Backward -> Update`가 이 순서여야 하는 이유:

- 각 단계가 앞 단계의 결과를 재료로 쓴다. Forward가 logits를 만들어야 Loss가 계산된다. Loss가 forward 때 저장한 확률과 정답이 있어야 Backward가 `(p − t) / B`에서 출발할 수 있다. Backward가 dW, db를 채워야 Update가 W를 고칠 수 있다.
- Backward는 forward에서 저장한 값(Affine의 입력 x, ReLU의 mask)을 다시 쓴다. 그래서 같은 배치의 forward가 반드시 먼저 끝나 있어야 한다.
- Update는 그 배치의 backward가 끝난 뒤에 한다. backward 도중에 W를 바꾸면 `dx = dout @ W.T`가 이미 바뀐 W로 계산되어 기울기가 틀어진다.

## 2. 핵심 구현

### 2.1 Affine

- `x @ W + b`에서 각 배열의 shape: x (128, 784) @ W (784, 128) → (128, 128). b (128,)는 브로드캐스팅으로 128행 모두에 똑같이 더해진다. 가운데 숫자(784)가 맞아야 곱해진다.
- `dW = x.T @ dout`이 되는 이유: forward에서 W와 곱해진 상대가 x이므로, W의 기울기에는 x가 들어간다. W 하나를 배치의 모든 사진이 같이 썼으므로 사진마다 "x × dout"을 구해 더한다. 행렬곱 `x.T @ dout`이 이 "곱해서 합"을 한 번에 하고, 결과 shape (784, 128)도 W와 같아진다.
- `db`를 batch 방향으로 합산하는 이유: b는 모든 사진에 똑같이 더해졌으므로 사진마다의 기울기(dout)를 모두 더한다. 그래서 `axis=0`(세로, 사진 방향)으로 합한다. `axis=1`로 더하면 출력끼리 더해져서 shape가 틀어진다.
- forward 입력을 저장해야 하는 이유: backward에서 `dW = x.T @ dout`을 계산할 때 x가 필요하다. forward가 끝나면 x는 사라지므로 `self.x`에 챙겨 둔다.

### 2.2 ReLU

- forward에서 저장한 mask: `x <= 0`인 위치를 True로 표시한 배열이다. forward에서 0으로 막은 칸이 어디인지 기억한다.
- backward에서 gradient가 0이 되는 위치와 이유: mask가 True인 칸, 즉 forward 때 막힌 칸이다. ReLU의 기울기는 양수 구간에서 1, 0 이하 구간에서 0이므로 `dout × 1` 또는 `dout × 0`이 된다. 막힌 뉴런은 이번 사진에서 loss에 영향을 주지 못했으니 책임(기울기)도 0이다. x = 0은 꺾이는 점이라 기울기를 0으로 약속한다.

### 2.3 SoftmaxWithLoss

- logits와 확률의 차이: logits는 Affine 2의 출력으로, 클래스별 점수다. 음수도 있고 합이 1이 아니다. 확률은 logits를 소프트맥스로 가공한 값으로, 행마다 0~1이고 합이 1이다. 출력층에는 활성화 함수가 없고, 확률은 SoftmaxWithLoss 안에서 만든다.
- max-shift를 적용한 이유: exp는 값이 조금만 커도 무한대(inf)가 되어 nan이 난다. 행마다 최댓값을 빼면 가장 큰 값이 0이 되어 exp가 1을 넘지 않는다. 같은 행 전체에서 같은 수를 빼면 분자와 분모에 같은 수가 곱해져 약분되므로 확률은 그대로다.
- 모든 logits가 같을 때 loss가 `ln(10)`인 이유: logits가 모두 같으면 exp도 모두 같아서 10개 클래스 확률이 각각 1/10이 된다. 정답 칸 확률도 1/10이므로 loss = −ln(1/10) = ln(10) = 2.3026이다.
- gradient가 `(확률 - 정답 one-hot) / batch_size`가 되는 의미: 정답 칸은 음수(확률 − 1)라서 업데이트 때 그 점수가 올라가고, 오답 칸은 양수라서 내려간다. 크기는 얼마나 틀렸는지다. 정답 확률이 낮을수록 세게 민다. forward에서 loss를 배치 평균으로 냈으므로 기울기도 B로 나눈다.

### 2.4 SGD와 학습 루프

- gradient 반대 방향으로 이동하는 이유: 기울기 dW는 "W를 키우면 loss가 얼마나 커지나"이다. loss를 줄여야 하므로 반대로 간다. `W −= lr × dW` 하나로 기울기가 양수면 W를 줄이고, 음수면 키운다.
- 파라미터를 제자리에서 갱신해야 하는 이유: params dict와 Affine 레이어가 같은 배열 객체를 공유한다. `params[key] = params[key] - lr * grad`처럼 새 배열을 대입하면 params만 새 배열을 가리키고, 레이어는 옛 배열을 계속 써서 학습이 안 된다. `-=`는 배열 안의 값을 직접 고치므로 양쪽에 반영된다.
- 한 미니배치에서 실행한 네 단계:
  1. `logits = model.forward(x_batch, train=True)`
  2. `loss = criterion.forward(logits, y_batch)`
  3. `model.backward(criterion.backward())` → 각 Affine의 dW, db가 저장되어 `model.grads`가 채워진다.
  4. `optimizer.update(model.params, model.grads)`

## 3. 검증 결과

| 검증 | 실행 조건 | 결과 | 무엇을 확인했는가 |
| --- | --- | --- | --- |
| 작은 배열 단위 테스트 | 각 함수 | Day1 13개, Day2 26개, Day3 10개 통과 | 값과 shape |
| 초기 loss | `ln(10)`과 비교 | 2.4359 (ln(10) = 2.3026, 학습 전 모델, 128장) | 출력층 forward |
| gradient check | 최대 상대 오차 | 0.00e+00 (허용 1e-6), 통과 | backward 수학적 일치 |
| 학습 Smoke | 인공 데이터 | 1.650 -> 0.007, 모든 파라미터 변화 True | 네 단계 연결과 parameter 변화 |
| 전체 테스트 | `pytest tests/ -v` | 36 passed | 전체 불변조건 |

인공 데이터 정확도 검사는 학습 연결을 확인하는 테스트일 뿐 MNIST 성능 목표가 아닙니다.

- 초기 loss는 He 초기화로 logits가 조금씩 달라서 ln(10)과 정확히 같지 않다. 과제 기준(2.0~2.8) 안이다.
- gradient check의 0.00e+00은 차이가 1e-8 이하이면 0으로 기록하는 제공 코드 때문이다.

## 4. MNIST 실행 관찰

| 항목 | 값 |
| --- | --- |
| hidden size | 128 |
| optimizer / learning rate | SGD / 0.1 |
| epochs / batch size | 10 / 128 |
| 파라미터 수 | 101,770 (784×128 + 128 + 128×10 + 10) |
| 첫 epoch loss | 0.4561 |
| 마지막 epoch loss | 0.0903 |
| 관찰한 정확도 | 97.05% (테스트 10,000장) |
| 실행 시간 | 15.1초 (CPU, epoch당 약 1.5초) |

정확도는 실행 상태를 관찰하기 위한 값이며 제출 통과 기준이 아닙니다.

학습 전 모델은 테스트 정확도 9.87%로 무작위 수준이었다. 테스트 첫 10장(정답 `7 2 1 0 4 1 4 9 5 9`)에 대해 학습 전에는 `3 2 2 3 2 2 2 2 1 0`으로 1장만 맞혔고, 학습 후에는 `7 2 1 0 4 1 4 9 6 9`로 9장을 맞혔다. 틀린 1장은 5를 6으로 본 경우다.

추가 관찰(선택 심화): epoch과 데이터를 바꿔 과적합을 관찰한 실험은 [README](README.md)와 `docs/overfit-experiment-plan.md`에 정리했다.

## 5. 오류와 해결 과정

| 증상 | 처음 세운 가설 | 확인한 최소 입력 | 실제 원인 | 수정 후 검증 |
| --- | --- | --- | --- | --- |
| ReLU forward 뒤에 입력 x까지 0으로 바뀜 | (작성) | `[-2.0, 0.5, 0.0, 3.0]` | `out = x`는 새 배열이 아니라 같은 배열에 이름만 하나 더 붙인다. out을 고치면 x도 바뀐다 | `out = x.copy()`, ReLU 테스트 통과 |
| Softmax 확률 합이 1이 아니고, 큰 logits에서 nan | (작성) | 2행 3열 logits, 큰 값을 넣은 logits | `np.sum`에 axis가 없어 전체 합으로 나눴고, max를 뺀 값이 아닌 원래 logits에 exp를 적용했다. `logits -= row_max`로 입력도 바꿨다 | `axis=1, keepdims=True`, `stable_logits` 새 변수 사용, Softmax 테스트 통과 |
| 모든 logits가 0인 테스트만 통과하고 나머지 loss 테스트 실패 | (작성) | logits 전부 0 vs 서로 다른 logits | 확률이 모두 같은 경우라 버그가 가려졌다. log를 먼저 취하고 clip을 나중에 걸어 값이 모두 하한으로 잘렸고, 정답 칸 선택과 평균도 빠져 있었다 | clip → log 순서, `y_prob[np.arange(B), y_true]` 후 평균. 테스트가 우연히 통과할 수 있다는 것을 확인 |
| Affine backward에서 `AttributeError` | (작성) | 테스트 실행 | forward는 `self.x`로 저장했는데 backward에서 `self.X`로 읽었다 | 이름 통일 |
| `db.shape`가 `(1, 3)`으로 b와 다름 | (작성) | 출력 3개짜리 작은 Affine | 배치 방향이 아닌 `axis=1, keepdims=True`로 합했다 | `np.sum(dout, axis=0)`, shape 확인 |
| `dx` shape 불일치 | (작성) | 같은 작은 Affine | dx 계산에 `x.T`를 썼다. x의 기울기에는 x와 곱해진 상대인 W가 들어가야 한다 | `dout @ W.T`, gradient check 통과 |
| SGD 테스트 4개 실패: ACTUAL −1.0, DESIRED −0.01 | (작성) | 테스트의 grad = 1, lr = 0.01 | lr을 곱하지 않아 기울기를 통째로 뺐다(100배 차이) | `-= grads[key] * self.lr`, SGD 테스트 4개 통과 |
| train에서 `TypeError: 'Adam' object is not callable` | (작성) | Smoke 테스트 실행 | `optimizer(...)`로 객체를 함수처럼 불렀다 | `optimizer.update(...)` |
| (에러 없이 잘못됨) update에 기울기 대신 다른 값을 넘김 | (작성) | 코드 리뷰 | `model.backward`의 반환값은 입력에 대한 기울기 dx (128, 784)다. W·b의 기울기는 각 층에 저장되어 `model.grads`에 있다 | `optimizer.update(model.params, model.grads)` |
| (에러 없이 잘못됨) 매 반복 6만 장 전체로 학습 | (작성) | 코드 리뷰 | 반복문이 잘라 준 `x_batch` 대신 `x_train`을 넣었다 | `x_batch`, `y_batch`로 수정, Smoke 테스트 6개 통과 |
| 노트북에서 `No module named 'activations'` | (작성) | 에러 메시지의 `In[1]` | 환경설정 셀을 건너뛰어 `src`가 import 경로에 추가되지 않았다 | 환경설정 셀부터 실행 |
| matplotlib import 시 DLL 차단 | (작성) | 터미널에서 `import matplotlib.pyplot` | Windows 스마트 앱 컨트롤이 서명 없는 DLL을 차단했다. 코드 문제가 아니다 | 그래프는 Colab에서 그림 |
| (팀원 작성) |  |  |  |  |

## 6. 참고와 AI 사용 기록

| 출처 | 질문·참고 내용 | 내가 먼저 시도한 것 | 직접 검증한 방법 |
| --- | --- | --- | --- |
| 교재 | 『밑바닥부터 시작하는 딥러닝』 3~5장: 소프트맥스, 손실 함수, 계산 그래프와 국소적 미분 | 책을 읽고 연쇄법칙을 내 말로 정리 | 작은 배열로 손계산 후 코드와 비교 |
| 전공 강의 | 전북대 딥러닝 Lec8(PyTorch MNIST), HW1(수화 MNIST) | 수화 데이터를 과적합 실험에 재사용 | 우리 코드의 테스트 76.2%가 HW1(PyTorch, 다른 구조·설정)의 71.7%와 비슷한 범위인지 확인 |
| AI (Claude) | 개념 설명: 편미분, 연쇄법칙, 역전파가 기울기를 넘기는 방식, 제자리 갱신 | 먼저 내 말로 가설을 세우고 틀린 부분만 지적받음 | 단위 테스트, gradient check |
| AI (Claude) | 오류 메시지 해석 (5절의 AttributeError, AssertionError, TypeError, DLL 차단 등) | TODO는 직접 구현하고, 실패하면 에러부터 같이 확인 | 수정 후 해당 테스트 재실행 |
| AI (Claude) | 선택 심화 실험 도구 작성: `experiments/overfit.py`, `experiments/overfit_plots.ipynb`, 구조도 SVG | 실험 질문과 흐름(30 → 100 epoch, 데이터 양, 데이터 종류)은 직접 설계 | 같은 seed로 다시 돌려 결과가 같은지 확인, CSV와 그래프 숫자 대조 |
| AI (Claude) | 발표 README와 대본 초안 | 발표 흐름과 결론은 직접 정하고 문장을 고침 | 문서의 숫자를 CSV와 대조 |
| (팀원 작성) |  |  |  |

TODO 함수(Affine, ReLU, SoftmaxWithLoss, SGD, train)는 직접 작성했다. AI는 작성한 코드를 확인하고 에러 원인을 설명하는 데 썼다.

## 7. 회고

- 이제 코드와 shape으로 설명할 수 있는 개념: (작성)
- 아직 설명하기 어려운 개념: (작성)
- 다시 구현한다면 먼저 확인할 것: (작성)
