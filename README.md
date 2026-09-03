# Direct-PV Attention

QK score와 softmax weight를 외부 메모리에 materialize하지 않고, K/V tile 안에서 곧바로 `(L, N)` state로 누적하는 attention dataflow 연구입니다.

## 핵심 식

표준 scaled dot-product attention은

\[
S = \frac{QK^T}{\sqrt{d}}, \qquad P = \operatorname{softmax}(S), \qquad O = PV.
\]

Query를 base-2 softmax 입력으로 바꾸면

\[
q' = \frac{\log_2 e}{\sqrt{d}}q, \qquad z_j=q'\cdot k_j.
\]

한 query row에 공통인 anchor \(A\)에 대해 다음 weight를 쓰면

\[
w_j=2^{z_j-A}=2^{-A}\exp\!\left(\frac{q\cdot k_j}{\sqrt d}\right).
\]

공통 상수 \(2^{-A}\)는 분자·분모에서 사라진다.

\[
O=\frac{\sum_j w_jv_j}{\sum_jw_j}.
\]

따라서 K/V tile \(R\)마다 score와 weight는 on-chip temporary로만 존재하며, 남는 state는 다음 두 개다.

\[
L \leftarrow L+W_R\mathbf{1}, \qquad N\leftarrow N+W_RV_R, \qquad O=N/L.
\]

## 범위

- 이 저장소는 Direct-PV의 수학적 동치, fixed-anchor split-KV state merge, 공정한 Tensor Core 비교를 위한 실험 자산을 담는다.
- FlashAttention 계열도 일반적으로 score/probability의 HBM materialization을 피한다. 그러므로 이 연구의 검증 대상은 단순 fusion 자체가 아니라 fixed anchor가 state update와 partition merge를 얼마나 단순화하는지다.
- `S/P` 중간 tensor의 이상적 제거량은 naive full-prefill 구현이 두 tensor를 각각 한 번 쓰고 읽는다는 가정에서 `4·B·H·M·N·b` bytes다. 실제 HBM traffic과 시간은 GPU profiler로 확인해야 한다.

## 구성

| 경로 | 역할 |
|---|---|
| `docs/Direct_PV_Attention_Report_ko.docx` | HBM dataflow 중심 연구 보고서 |
| `notebooks/direct_pv_verification.ipynb` | 실행된 FP64 수식 검증: base-2, causal, tail tile, D=128, fixed-anchor split-KV merge |
| `benchmarks/tensorcore_dpv_fair_benchmark.py` | 동일 Tensor Core skeleton에서 online/fixed/FC-ET를 비교하기 위한 CUDA/Triton 실험 스크립트 |
| `benchmarks/tensorcore_dpv_qwen3_fair_benchmark.ipynb` | Qwen3 tensor를 이용한 공정 비교 실험 노트북 |

## 빠른 검증

`notebooks/direct_pv_verification.ipynb`는 NumPy만 필요하며, 실행 결과가 포함되어 있다. 성능이나 실제 GPU 메모리 transaction을 증명하는 도구는 아니다. GPU kernel 및 HBM store/load 검증은 CUDA profiler와 `benchmarks/tensorcore_dpv_fair_benchmark.py`를 사용한다.

## 재현성 기준

성능 비교에서는 아래 조건을 같게 유지한다.

1. 동일한 QK/PV Tensor Core tile, dtype, GQA layout, causal mask와 output dtype
2. `online`과 `fixed anchor`는 state update만 다르게 구성
3. HBM materialization 여부는 kernel source가 아니라 profiler의 global store/load로 확인
4. fixed anchor는 oracle/upper-bound와 deployable anchor를 구분해 보고

## 라이선스

연구용 작업 저장소입니다. 외부 공개 전에는 모델 가중치, 데이터, 실행 환경 및 소속 규정을 별도로 확인하세요.
