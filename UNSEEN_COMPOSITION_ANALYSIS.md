# Unseen Composition 성능 저하 원인 분석

## 문제 정의

**Compositional Generalization (조합적 일반화)**란 학습한 개념들을 새로운 조합으로 이해하는 능력입니다.

```
학습 데이터:
  - "red apple" (빨간 사과)
  - "big car" (큰 자동차)

테스트 (Unseen Composition):
  - "red car" (빨간 자동차) → 학습에서 본 적 없는 조합
  - "big apple" (큰 사과) → 학습에서 본 적 없는 조합
```

인간은 "red"와 "apple", "big"과 "car"를 **독립적인 개념**으로 학습하여 새로운 조합에 자연스럽게 적용합니다. 그러나 본 프로젝트의 네트워크는 이러한 조합적 일반화에서 성능이 저하됩니다.

---

## 핵심 원인 요약

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                    UNSEEN COMPOSITION 실패의 근본 원인                           │
├─────────────────────────────────────────────────────────────────────────────────┤
│                                                                                 │
│   ┌─────────────────────────────────────────────────────────────────────────┐  │
│   │                                                                         │  │
│   │   Attribute와 Object가 "분리"(Disentangle)되지 않고                      │  │
│   │   "얽힘"(Entangle) 상태로 학습됨                                        │  │
│   │                                                                         │  │
│   │   → "red"의 의미가 "apple"과 결합된 문맥에서만 학습됨                    │  │
│   │   → 새로운 조합 "red car"에서 "red"를 올바르게 적용하지 못함             │  │
│   │                                                                         │  │
│   └─────────────────────────────────────────────────────────────────────────┘  │
│                                                                                 │
└─────────────────────────────────────────────────────────────────────────────────┘
```

---

## 원인 1: BERT의 Contextualized Embedding

### 문제가 되는 코드

```python
# groundingdino.py (라인 259-290)

# 전체 캡션을 한번에 토크나이징
tokenized = self.tokenizer(captions, padding="longest", return_tensors="pt")

# BERT로 전체 문장 인코딩
bert_output = self.bert(**tokenized_for_encoder)
encoded_text = self.feat_map(bert_output["last_hidden_state"])  # (B, L, 256)
```

### 구조적 문제

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                    BERT Contextualized Embedding의 문제                         │
├─────────────────────────────────────────────────────────────────────────────────┤
│                                                                                 │
│   입력: "red apple on table"                                                    │
│                                                                                 │
│   ┌─────────────────────────────────────────────────────────────────────────┐  │
│   │                         BERT Encoder                                    │  │
│   │                                                                         │  │
│   │   [CLS]   red    apple    on    table    [SEP]                         │  │
│   │     │      │       │      │       │        │                           │  │
│   │     ▼      ▼       ▼      ▼       ▼        ▼                           │  │
│   │   ┌────┐ ┌────┐ ┌─────┐ ┌────┐ ┌─────┐ ┌─────┐                        │  │
│   │   │ h₀ │ │ h₁ │ │ h₂  │ │ h₃ │ │ h₄  │ │ h₅  │                        │  │
│   │   └────┘ └────┘ └─────┘ └────┘ └─────┘ └─────┘                        │  │
│   │                                                                         │  │
│   │   각 토큰의 임베딩은 전체 문맥에 의해 결정됨                              │  │
│   │                                                                         │  │
│   └─────────────────────────────────────────────────────────────────────────┘  │
│                                                                                 │
│   문제:                                                                         │
│   ┌─────────────────────────────────────────────────────────────────────────┐  │
│   │                                                                         │  │
│   │   h₁("red" in "red apple") ≠ h₁'("red" in "red car")                   │  │
│   │                                                                         │  │
│   │   BERT의 Self-Attention이 "red"의 의미를 "apple" 문맥에서 계산          │  │
│   │   → "red"가 "apple"에 종속된 표현을 학습                                │  │
│   │                                                                         │  │
│   └─────────────────────────────────────────────────────────────────────────┘  │
│                                                                                 │
└─────────────────────────────────────────────────────────────────────────────────┘
```

### 이론적 배경

**BERT의 Contextualized Representation**:
- BERT는 각 토큰을 **전체 문장의 문맥**에서 인코딩합니다
- 12개 Transformer 레이어를 통과하며 모든 토큰이 상호 정보 교환
- 결과적으로 "red"의 임베딩은 순수한 "빨간색"의 의미가 아닌, **"사과의 빨간색"**으로 특화됨

**Compositional Generalization 관점에서의 문제**:
- Lake & Baroni (2018): "Generalization without systematicity"
- 신경망은 개별 개념을 학습하는 것이 아니라 **조합 자체를 암기**하는 경향
- BERT의 contextualized embedding이 이 문제를 악화시킴

---

## 원인 2: Subject/Attribute 마스크의 착시적 분리

### 문제가 되는 코드

```python
# groundingdino.py (라인 245-251, 297-299)

# 캡션을 subject, context, attribute로 분할 (이름만 분리)
subject, context, att = split_caption(caption, self.anno)
# 예: "red apple" → subject: "red apple", attribute: "red"

# 토큰 ID 매칭으로 마스크 생성
text_subject_mask = (tokenized["input_ids"].unsqueeze(2) ==
                     tokenized_subject["input_ids"].unsqueeze(1)).any(dim=2) & mask
text_attribute_mask = (tokenized["input_ids"].unsqueeze(2) ==
                       tokenized_attribute["input_ids"].unsqueeze(1)).any(dim=2) & attr_mask
```

### 구조적 문제

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                    마스크 기반 "분리"의 한계                                     │
├─────────────────────────────────────────────────────────────────────────────────┤
│                                                                                 │
│   의도한 동작:                                                                  │
│   ┌─────────────────────────────────────────────────────────────────────────┐  │
│   │   "red apple" → attribute: "red" (독립적 색상 개념)                     │  │
│   │                  subject: "apple" (독립적 객체 개념)                    │  │
│   └─────────────────────────────────────────────────────────────────────────┘  │
│                                                                                 │
│   실제 동작:                                                                    │
│   ┌─────────────────────────────────────────────────────────────────────────┐  │
│   │                                                                         │  │
│   │   BERT 통과 후 encoded_text:                                            │  │
│   │   ┌──────────────────────────────────────────────────────────────────┐ │  │
│   │   │ [CLS]   red_in_apple_context   apple_with_red   [SEP]            │ │  │
│   │   │   ↑          ↑                      ↑             ↑              │ │  │
│   │   │   │          │                      │             │              │ │  │
│   │   │   │    text_attribute_mask = True   │             │              │ │  │
│   │   │   │          │                      │             │              │ │  │
│   │   │   │          ▼                      │             │              │ │  │
│   │   │   │    추출된 "attribute":          │             │              │ │  │
│   │   │   │    이미 apple 문맥에 오염됨!    │             │              │ │  │
│   │   └──────────────────────────────────────────────────────────────────┘ │  │
│   │                                                                         │  │
│   └─────────────────────────────────────────────────────────────────────────┘  │
│                                                                                 │
│   핵심: 마스크는 "위치"만 선택할 뿐, "의미적 분리"는 수행하지 않음              │
│                                                                                 │
└─────────────────────────────────────────────────────────────────────────────────┘
```

### 이론적 배경

**Token Selection ≠ Concept Disentanglement**:
- 마스크로 특정 토큰을 "선택"하는 것은 해당 토큰의 임베딩에서 **특정 개념만 추출**하는 것이 아님
- BERT 임베딩은 이미 전체 문맥 정보를 포함
- Andreas (2019): "Compositional structure can emerge automatically, but requires specific architectural biases"

**필요했던 것: Disentangled Representation**
- Attribute와 Object가 **독립적인 벡터 공간**에서 표현되어야 함
- Higgins et al. (2017): β-VAE for disentangled representations
- 현재 구조에서는 이러한 분리가 구조적으로 강제되지 않음

---

## 원인 3: Contrastive Loss의 Entangled 학습

### 문제가 되는 코드

```python
# criterion.py (라인 175, 186-190)

token_masks = outputs['token_masks']  # = text_attribute_mask

# Positive text embedding 계산
pos_token_mask = token_masks[i].unsqueeze(0)
pos_txt = txt_embs[i].unsqueeze(0)
pos_txt_emb_sum = torch.sum(pos_txt * pos_token_mask.unsqueeze(-1), dim=1)
pos_txt_emb = pos_txt_emb_sum / pos_token_mask.sum(dim=1, keepdim=True)  # 평균
```

### 구조적 문제

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                    Contrastive Loss의 Entanglement 강화                         │
├─────────────────────────────────────────────────────────────────────────────────┤
│                                                                                 │
│   학습 과정:                                                                    │
│                                                                                 │
│   Image: 🍎 (빨간 사과)          Caption: "red apple"                           │
│                                                                                 │
│   ┌─────────────────────────────────────────────────────────────────────────┐  │
│   │   pos_txt_emb = mean(BERT("red apple")[attribute_mask])                 │  │
│   │              = mean(h_red_in_apple_context)                             │  │
│   │                                                                         │  │
│   │   img_embs   = 빨간 사과 영역의 visual features                          │  │
│   │                                                                         │  │
│   │   Contrastive Learning:                                                 │  │
│   │   maximize: similarity(img_embs, pos_txt_emb)                           │  │
│   │                                                                         │  │
│   │   결과: img_embs ≈ "red_in_apple_context" 임베딩에 정렬                  │  │
│   │                                                                         │  │
│   └─────────────────────────────────────────────────────────────────────────┘  │
│                                                                                 │
│   테스트 시 (Unseen Composition):                                               │
│                                                                                 │
│   Image: 🚗 (빨간 자동차)        Caption: "red car"                             │
│                                                                                 │
│   ┌─────────────────────────────────────────────────────────────────────────┐  │
│   │   txt_emb_test = mean(BERT("red car")[attribute_mask])                  │  │
│   │               = mean(h_red_in_car_context)                              │  │
│   │                                                                         │  │
│   │   문제:                                                                  │  │
│   │   h_red_in_apple_context ≠ h_red_in_car_context                        │  │
│   │                                                                         │  │
│   │   학습된 img_embs는 "apple 문맥의 red"에만 잘 반응                       │  │
│   │   "car 문맥의 red"에는 제대로 반응하지 못함                              │  │
│   │                                                                         │  │
│   └─────────────────────────────────────────────────────────────────────────┘  │
│                                                                                 │
└─────────────────────────────────────────────────────────────────────────────────┘
```

### 이론적 배경

**Contrastive Learning의 한계**:
- Contrastive Loss는 **positive pair를 가깝게, negative pair를 멀리** 배치
- 그러나 positive pair 자체가 entangled representation이면, entanglement가 **강화**됨
- Tian et al. (2020): "What makes for good views for contrastive learning"

**Negative Sampling의 문제**:
```python
# criterion.py (라인 193-194)
idxes_for_img = np.where(np.array(mask_bi) == bi)[0]
neg_idxes = [k for k in idxes_for_img if k != i]
```
- Negative는 **같은 이미지의 다른 캡션**
- "red apple" vs "green apple" → 색상만 다른 경우
- 이러한 negative는 오히려 **객체(apple)에 대한 의존성을 강화**
- "red"가 apple과 함께 있을 때만 positive로 학습됨

---

## 원인 4: Cross-Attention의 결합된 표현 사용

### 문제가 되는 코드

```python
# transformer.py (라인 318-335)

text_subject_mask = text_dict["text_subject_mask"]
text_context_mask = text_dict["text_context_mask"]

# 이미 BERT를 통과한 encoded_text에서 추출
subject_text_tokens = [text[mask] for text, mask in
                       zip(text_dict["encoded_text"], text_subject_mask)]
context_text_tokens = [text[mask] for text, mask in
                       zip(text_dict["encoded_text"], text_context_mask)]

# Cross-attention 수행
lower_tokens = self.cross_attention(lower_tokens, padded_subject_text_tokens)
higher_tokens = self.cross_attention(higher_tokens, padded_context_text_tokens)
updated_lower_tokens = self.cross_attention(lower_tokens, higher_tokens)
```

### 구조적 문제

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                    Cross-Attention의 Entangled Key/Value                        │
├─────────────────────────────────────────────────────────────────────────────────┤
│                                                                                 │
│   의도:                                                                         │
│   ┌─────────────────────────────────────────────────────────────────────────┐  │
│   │   lower_tokens (visual) ← Cross-Attn ← subject_text ("red apple")       │  │
│   │                                                                         │  │
│   │   "red apple"이라는 개념으로 visual features 조건화                     │  │
│   └─────────────────────────────────────────────────────────────────────────┘  │
│                                                                                 │
│   실제 문제:                                                                    │
│   ┌─────────────────────────────────────────────────────────────────────────┐  │
│   │                                                                         │  │
│   │   subject_text_tokens = BERT("red apple")[subject_mask]                 │  │
│   │                                                                         │  │
│   │   ┌──────────────────────────────────────────────────────────────────┐ │  │
│   │   │  Cross-Attention:                                                │ │  │
│   │   │                                                                  │ │  │
│   │   │  Q = lower_tokens (visual proposals)                             │ │  │
│   │   │  K = subject_text_tokens (entangled: red+apple)                  │ │  │
│   │   │  V = subject_text_tokens (entangled: red+apple)                  │ │  │
│   │   │                                                                  │ │  │
│   │   │  Attention(Q, K, V) = softmax(QK^T/√d) × V                       │ │  │
│   │   │                                                                  │ │  │
│   │   │  K와 V가 이미 entangled → 결과도 entangled                       │ │  │
│   │   └──────────────────────────────────────────────────────────────────┘ │  │
│   │                                                                         │  │
│   │   Visual tokens가 "red-apple 복합 개념"에 정렬됨                       │  │
│   │   "red" 단독 또는 "apple" 단독 개념이 아님                             │  │
│   │                                                                         │  │
│   └─────────────────────────────────────────────────────────────────────────┘  │
│                                                                                 │
└─────────────────────────────────────────────────────────────────────────────────┘
```

### 이론적 배경

**Cross-Attention의 Information Bottleneck**:
- Cross-Attention은 Query가 Key-Value로부터 정보를 선택적으로 가져옴
- **Key-Value 자체가 entangled**되어 있으면, 가져오는 정보도 entangled
- Goyal et al. (2019): "RIMs - Recurrent Independent Mechanisms"
- 모듈 간 정보 공유가 제한되어야 독립적 개념 학습 가능

---

## 원인들의 상호 작용 (연쇄 효과)

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                         ENTANGLEMENT의 연쇄 효과                                │
├─────────────────────────────────────────────────────────────────────────────────┤
│                                                                                 │
│   1. BERT 인코딩                                                                │
│      ┌───────────────────────────────────────────────────────────────────────┐ │
│      │ "red apple" → BERT → [h_red_entangled_with_apple, h_apple_with_red]  │ │
│      └───────────────────────────────────────────────────────────────────────┘ │
│                           │                                                     │
│                           ▼                                                     │
│   2. 마스크 추출 (착시적 분리)                                                  │
│      ┌───────────────────────────────────────────────────────────────────────┐ │
│      │ attribute_tokens = h_red_entangled_with_apple (여전히 entangled)      │ │
│      └───────────────────────────────────────────────────────────────────────┘ │
│                           │                                                     │
│                           ▼                                                     │
│   3. Cross-Attention                                                            │
│      ┌───────────────────────────────────────────────────────────────────────┐ │
│      │ visual_tokens ← Attn ← entangled_text_tokens                          │ │
│      │ visual_tokens도 entangled됨                                           │ │
│      └───────────────────────────────────────────────────────────────────────┘ │
│                           │                                                     │
│                           ▼                                                     │
│   4. Contrastive Loss                                                           │
│      ┌───────────────────────────────────────────────────────────────────────┐ │
│      │ entangled_visual ↔ entangled_text 정렬                                │ │
│      │ Entanglement이 더욱 강화됨                                             │ │
│      └───────────────────────────────────────────────────────────────────────┘ │
│                           │                                                     │
│                           ▼                                                     │
│   5. 추론 시                                                                    │
│      ┌───────────────────────────────────────────────────────────────────────┐ │
│      │ "red car" 입력 → BERT → h_red_entangled_with_car                      │ │
│      │                                                                       │ │
│      │ 학습된 모델: h_red_entangled_with_apple에 최적화됨                     │ │
│      │ h_red_entangled_with_apple ≠ h_red_entangled_with_car                │ │
│      │                                                                       │ │
│      │ → Unseen Composition 실패!                                            │ │
│      └───────────────────────────────────────────────────────────────────────┘ │
│                                                                                 │
└─────────────────────────────────────────────────────────────────────────────────┘
```

---

## 정리: 근본 원인과 구조적 한계

| 구성요소 | 문제점 | 영향 |
|----------|--------|------|
| **BERT Encoder** | Contextualized embedding으로 attribute-object 얽힘 | 모든 downstream 처리에 entangled 표현 전파 |
| **Mask-based Extraction** | 위치 선택만 수행, 의미적 분리 불가 | 분리된 것처럼 보이지만 실제로는 entangled |
| **Cross-Attention** | Entangled K/V로 visual tokens 조건화 | Visual representation도 entangled |
| **Contrastive Loss** | Entangled pair로 학습 | Entanglement 강화, 새 조합 일반화 실패 |

### 핵심 통찰

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                                                                                 │
│   현재 아키텍처는 "조합을 암기"하도록 설계됨                                     │
│                                                                                 │
│   - BERT: 조합을 하나의 문맥으로 처리                                           │
│   - Cross-Attention: 조합된 표현으로 conditioning                               │
│   - Contrastive: 조합된 쌍으로 학습                                             │
│                                                                                 │
│   Compositional Generalization을 위해서는:                                      │
│   - Attribute와 Object의 독립적 인코딩                                          │
│   - Compositional attention (개념별 별도 처리)                                  │
│   - Disentangled representation learning                                        │
│                                                                                 │
└─────────────────────────────────────────────────────────────────────────────────┘
```

---

## 참고 문헌

1. **Lake, B. M., & Baroni, M. (2018)**. "Generalization without systematicity: On the compositional skills of sequence-to-sequence recurrent networks." *ICML*

2. **Andreas, J. (2019)**. "Measuring compositionality in representation learning." *ICLR*

3. **Higgins, I., et al. (2017)**. "β-VAE: Learning basic visual concepts with a constrained variational framework." *ICLR*

4. **Goyal, A., et al. (2019)**. "Recurrent Independent Mechanisms." *ICLR*

5. **Devlin, J., et al. (2019)**. "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding." *NAACL*

6. **Tian, Y., et al. (2020)**. "What makes for good views for contrastive learning?" *NeurIPS*
