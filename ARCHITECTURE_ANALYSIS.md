# Referring Expression Counting - 학습 아키텍처 상세 분석

## 목차
1. [프로젝트 개요](#1-프로젝트-개요)
2. [전체 아키텍처 다이어그램](#2-전체-아키텍처-다이어그램)
3. [학습 파이프라인 상세 분석](#3-학습-파이프라인-상세-분석)
4. [네트워크 구성요소별 분석](#4-네트워크-구성요소별-분석)
5. [손실 함수 및 최적화](#5-손실-함수-및-최적화)
6. [이론적 근거](#6-이론적-근거)
7. [데이터 흐름 다이어그램](#7-데이터-흐름-다이어그램)

---

## 1. 프로젝트 개요

### 1.1 태스크 정의
**Referring Expression Counting (REC)**은 자연어 표현(referring expression)을 기반으로 이미지 내 특정 객체들의 **개수를 세고 위치를 찾는** 태스크입니다.

```
입력: 이미지 + 자연어 캡션 (예: "red cars on the street")
출력: 해당 객체들의 개수 + 중심점 좌표
```

### 1.2 기반 모델
이 프로젝트는 **GroundingDINO**를 기반으로 하며, 다음을 결합합니다:
- **DINO (Detection Transformer)**: 객체 탐지를 위한 트랜스포머 기반 모델
- **Grounding**: 자연어와 시각적 요소를 연결하는 기능

### 1.3 주요 특징
- **Point-based Localization**: 바운딩 박스 대신 중심점(center point)을 예측
- **Vision-Language Fusion**: 이미지와 텍스트의 양방향 어텐션
- **Two-Stage Detection**: 제안(proposal) 생성 후 정제(refinement)

---

## 2. 전체 아키텍처 다이어그램

### 2.1 고수준 아키텍처

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                        REFERRING EXPRESSION COUNTING                            │
├─────────────────────────────────────────────────────────────────────────────────┤
│                                                                                 │
│  ┌─────────────┐     ┌─────────────┐                                           │
│  │   Image     │     │   Caption   │                                           │
│  │  (H×W×3)    │     │  (Text)     │                                           │
│  └──────┬──────┘     └──────┬──────┘                                           │
│         │                   │                                                   │
│         ▼                   ▼                                                   │
│  ┌──────────────┐   ┌──────────────┐                                           │
│  │    Swin      │   │    BERT      │                                           │
│  │  Transformer │   │   Encoder    │                                           │
│  │   (Frozen)   │   │   (Frozen)   │                                           │
│  └──────┬───────┘   └──────┬───────┘                                           │
│         │                   │                                                   │
│         │    Multi-Scale    │    Text                                           │
│         │    Features       │    Embeddings                                     │
│         │                   │                                                   │
│         ▼                   ▼                                                   │
│  ┌─────────────────────────────────────┐                                       │
│  │      TRANSFORMER ENCODER            │                                       │
│  │  ┌─────────────────────────────┐   │                                       │
│  │  │  Bi-Attention Block (×6)    │   │                                       │
│  │  │  (Vision ↔ Language Fusion) │   │                                       │
│  │  └─────────────────────────────┘   │                                       │
│  │  ┌─────────────────────────────┐   │                                       │
│  │  │  Text Enhancer Layer (×6)   │   │                                       │
│  │  └─────────────────────────────┘   │                                       │
│  │  ┌─────────────────────────────┐   │                                       │
│  │  │  Deformable Self-Attention  │   │                                       │
│  │  │  (×6 layers)                │   │                                       │
│  │  └─────────────────────────────┘   │                                       │
│  └───────────────┬─────────────────────┘                                       │
│                  │                                                              │
│                  ▼                                                              │
│  ┌─────────────────────────────────────┐                                       │
│  │      TWO-STAGE PROPOSAL             │                                       │
│  │  ┌─────────────────────────────┐   │                                       │
│  │  │  Top-K Proposal Selection   │   │                                       │
│  │  │  (900 queries)              │   │                                       │
│  │  └─────────────────────────────┘   │                                       │
│  │  ┌─────────────────────────────┐   │                                       │
│  │  │  Cross-Attention Layer      │   │                                       │
│  │  │  (Subject/Context Tokens)   │   │                                       │
│  │  └─────────────────────────────┘   │                                       │
│  └───────────────┬─────────────────────┘                                       │
│                  │                                                              │
│                  ▼                                                              │
│  ┌─────────────────────────────────────┐                                       │
│  │      TRANSFORMER DECODER            │                                       │
│  │  ┌─────────────────────────────┐   │                                       │
│  │  │  Self-Attention             │   │                                       │
│  │  │  + Text Cross-Attention     │   │                                       │
│  │  │  + Deformable Cross-Attn    │   │                                       │
│  │  │  (×6 layers)                │   │                                       │
│  │  └─────────────────────────────┘   │                                       │
│  └───────────────┬─────────────────────┘                                       │
│                  │                                                              │
│                  ▼                                                              │
│  ┌─────────────────────────────────────┐                                       │
│  │          PREDICTION HEADS           │                                       │
│  │  ┌─────────────┐ ┌────────────────┐│                                       │
│  │  │ Class Embed │ │  BBox Embed    ││                                       │
│  │  │(Contrastive)│ │    (MLP)       ││                                       │
│  │  └──────┬──────┘ └───────┬────────┘│                                       │
│  └─────────┼────────────────┼─────────┘                                       │
│            │                │                                                   │
│            ▼                ▼                                                   │
│     ┌──────────┐    ┌──────────────┐                                           │
│     │pred_logits│   │pred_points   │                                           │
│     │(BS,900,256)│  │(BS,900,2)    │                                           │
│     └──────────┘    └──────────────┘                                           │
│                                                                                 │
└─────────────────────────────────────────────────────────────────────────────────┘
```

### 2.2 학습 파이프라인 플로우차트

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                           TRAINING PIPELINE                                     │
├─────────────────────────────────────────────────────────────────────────────────┤
│                                                                                 │
│    ┌──────────┐                                                                │
│    │  START   │                                                                │
│    └────┬─────┘                                                                │
│         │                                                                       │
│         ▼                                                                       │
│    ┌──────────────────┐                                                        │
│    │ Load Data        │                                                        │
│    │ - Images         │                                                        │
│    │ - Captions       │                                                        │
│    │ - GT Points      │                                                        │
│    └────────┬─────────┘                                                        │
│             │                                                                   │
│             ▼                                                                   │
│    ┌──────────────────┐                                                        │
│    │ Forward Pass     │                                                        │
│    │ model(images,    │                                                        │
│    │       captions)  │                                                        │
│    └────────┬─────────┘                                                        │
│             │                                                                   │
│             ▼                                                                   │
│    ┌──────────────────┐    ┌───────────────────────┐                          │
│    │ Outputs:         │    │ Targets:              │                          │
│    │ - pred_logits    │    │ - GT points (norm)    │                          │
│    │ - pred_points    │───▶│ - GT labels           │                          │
│    │ - img_embs       │    │ - caption_size        │                          │
│    │ - txt_embs       │    └───────────┬───────────┘                          │
│    └────────┬─────────┘                │                                       │
│             │                          │                                       │
│             ▼                          ▼                                       │
│    ┌──────────────────────────────────────────────┐                           │
│    │         HUNGARIAN MATCHER                     │                           │
│    │  ┌────────────────────────────────────────┐  │                           │
│    │  │ Cost Matrix = α×ClassCost + β×PointCost│  │                           │
│    │  │ Optimal Assignment via Linear Sum      │  │                           │
│    │  └────────────────────────────────────────┘  │                           │
│    └─────────────────────┬────────────────────────┘                           │
│                          │ indices                                             │
│                          ▼                                                     │
│    ┌──────────────────────────────────────────────┐                           │
│    │              LOSS COMPUTATION                 │                           │
│    │  ┌──────────────┐ ┌───────────────────────┐  │                           │
│    │  │ Focal Loss   │ │ L1 Loss              │  │                           │
│    │  │ (labels)     │ │ (points)             │  │                           │
│    │  │ weight: 5    │ │ weight: 1            │  │                           │
│    │  └──────┬───────┘ └─────────┬─────────────┘  │                           │
│    │         │                   │                 │                           │
│    │         │    ┌──────────────┴───────┐        │                           │
│    │         │    │ Contrastive Loss     │        │                           │
│    │         │    │ weight: 0.06         │        │                           │
│    │         │    └──────────┬───────────┘        │                           │
│    │         │               │                     │                           │
│    │         └───────┬───────┘                     │                           │
│    │                 │                             │                           │
│    │                 ▼                             │                           │
│    │         Total Loss = Σ(weight × loss)        │                           │
│    └─────────────────────┬────────────────────────┘                           │
│                          │                                                     │
│                          ▼                                                     │
│    ┌──────────────────────────────────────────────┐                           │
│    │           BACKPROPAGATION                     │                           │
│    │  loss.backward()                              │                           │
│    │  optimizer.step() [AdamW, lr=1e-5]           │                           │
│    └─────────────────────┬────────────────────────┘                           │
│                          │                                                     │
│                          ▼                                                     │
│    ┌──────────────────────────────────────────────┐                           │
│    │           EVALUATION METRICS                  │                           │
│    │  - MAE (Mean Absolute Error)                 │                           │
│    │  - RMSE                                       │                           │
│    │  - Precision, Recall, F1                     │                           │
│    └─────────────────────┬────────────────────────┘                           │
│                          │                                                     │
│                          ▼                                                     │
│                    ┌──────────┐                                                │
│                    │   END    │                                                │
│                    └──────────┘                                                │
│                                                                                 │
└─────────────────────────────────────────────────────────────────────────────────┘
```

---

## 3. 학습 파이프라인 상세 분석

### 3.1 데이터 로딩 (`image_loader.py`)

```python
# 데이터 구조
Image: Tensor[B, 3, H, W]     # 패딩된 이미지 배치
Captions: List[List[str]]      # 각 이미지당 여러 캡션
Shapes: List[(h, w)]           # 원본 이미지 크기
img_caps: List[(img_id, cap)]  # 이미지-캡션 쌍
```

**핵심 처리 과정:**
1. `Rec8KDataset`: REC-8K 데이터셋에서 이미지와 캡션 로드
2. `collate_fn`: 배치 내 이미지들을 최대 크기로 패딩
3. 한 이미지에 여러 캡션이 있을 경우, 각 캡션별로 별도 처리

### 3.2 Forward Pass (`groundingdino.py`)

#### 3.2.1 Caption 분할
```python
def split_caption(caption, anno):
    # 캡션을 Subject, Context, Attribute로 분할
    # 예: "blue cars on street"
    # → subject: "cars", context: "on street", attribute: "blue"
```

**목적**: 텍스트의 의미적 구성요소를 분리하여 더 정교한 Vision-Language 정렬 수행

#### 3.2.2 텍스트 인코딩 (BERT)
```python
tokenized = self.tokenizer(captions, padding="longest", return_tensors="pt")
bert_output = self.bert(**tokenized_for_encoder)
encoded_text = self.feat_map(bert_output["last_hidden_state"])  # (B, L, 256)
```

**처리 흐름:**
1. 캡션 토크나이징 (BERT tokenizer)
2. Special token masks 생성 (`[CLS]`, `[SEP]`, `.`)
3. BERT forward → hidden states 추출
4. Linear projection: 768 → 256 차원

#### 3.2.3 이미지 인코딩 (Swin Transformer)
```python
features, poss = self.backbone(samples)  # Multi-scale features
srcs = [self.input_proj[l](feat) for feat in features]  # Project to 256-dim
```

**Multi-scale Feature 추출:**
- Level 0: H/8 × W/8, 96 channels
- Level 1: H/16 × W/16, 192 channels
- Level 2: H/32 × W/32, 384 channels
- Level 3: H/64 × W/64, 768 channels

각 레벨은 256 차원으로 projection됨

### 3.3 Transformer Encoder

```
┌─────────────────────────────────────────────────────────────────┐
│                    ENCODER LAYER (×6)                           │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  Image Features ─────────┐      ┌───────── Text Features        │
│       (N, 256)           │      │           (L, 256)            │
│                          ▼      ▼                               │
│                   ┌─────────────────┐                           │
│                   │  BiAttention    │                           │
│                   │  Block          │                           │
│                   │  (V↔L Fusion)   │                           │
│                   └────────┬────────┘                           │
│                            │                                    │
│              ┌─────────────┴─────────────┐                      │
│              ▼                           ▼                      │
│       ┌─────────────┐             ┌─────────────┐               │
│       │ Deformable  │             │ Text        │               │
│       │ Self-Attn   │             │ Enhancer    │               │
│       └──────┬──────┘             └──────┬──────┘               │
│              │                           │                      │
│              ▼                           ▼                      │
│        Updated Image               Updated Text                 │
│        Features                    Features                     │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

#### 3.3.1 BiAttention Block (`fuse_modules.py`)
양방향 어텐션으로 Vision과 Language 특징을 상호 융합:

```python
class BiMultiHeadAttention:
    # V → L attention: 이미지가 텍스트에서 정보를 가져옴
    attn_output_v = torch.bmm(attn_probs_v, value_l_states)

    # L → V attention: 텍스트가 이미지에서 정보를 가져옴
    attn_output_l = torch.bmm(attn_probs_l, value_v_states)
```

#### 3.3.2 Multi-Scale Deformable Attention
```python
class MSDeformAttn:
    # 각 쿼리 포인트에서 K개의 샘플링 위치를 학습
    # 모든 feature level에 걸쳐 attention 수행
    sampling_offsets = self.sampling_offsets(query)  # (B, N, heads, levels, K, 2)
    attention_weights = self.attention_weights(query)  # (B, N, heads, levels*K)
```

### 3.4 Two-Stage Proposal Selection

```python
# Stage 1: Top-K proposals 선택
topk_logits = enc_outputs_class_unselected[:, :, 0]  # 신뢰도 점수
topk_proposals = torch.topk(topk_logits, 900, dim=1)[1]  # 상위 900개

# Stage 2: Subject/Context Cross-Attention
lower_idxes, higher_idxes = split_tokens(topk_proposals)  # 90% / 10% 분할

# Subject tokens와 lower proposals 간 cross-attention
lower_tokens = self.cross_attention(lower_tokens, padded_subject_text_tokens)

# Context tokens와 higher proposals 간 cross-attention
higher_tokens = self.cross_attention(higher_tokens, padded_context_text_tokens)

# Lower tokens를 higher tokens로 정제
updated_lower_tokens = self.cross_attention(lower_tokens, higher_tokens)
```

**설계 의도:**
- **Lower tokens (90%)**: 객체의 주요 특징(subject)과 관련
- **Higher tokens (10%)**: 문맥 정보(context)를 담당
- 두 그룹 간 cross-attention으로 문맥 정보를 객체 특징에 반영

### 3.5 Transformer Decoder

```
┌─────────────────────────────────────────────────────────────────┐
│                    DECODER LAYER (×6)                           │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│   Object Queries (900, 256)                                     │
│            │                                                    │
│            ▼                                                    │
│   ┌─────────────────┐                                          │
│   │  Self-Attention │  ← 쿼리들 간의 상호작용                     │
│   └────────┬────────┘                                          │
│            │                                                    │
│            ▼                                                    │
│   ┌─────────────────┐                                          │
│   │  Text Cross-    │  ← 텍스트 조건화                           │
│   │  Attention      │                                          │
│   └────────┬────────┘                                          │
│            │                                                    │
│            ▼                                                    │
│   ┌─────────────────┐                                          │
│   │  Deformable     │  ← 이미지 특징에서 정보 수집                │
│   │  Cross-Attn     │                                          │
│   └────────┬────────┘                                          │
│            │                                                    │
│            ▼                                                    │
│   ┌─────────────────┐                                          │
│   │  FFN            │                                          │
│   └────────┬────────┘                                          │
│            │                                                    │
│            ▼                                                    │
│   ┌─────────────────┐                                          │
│   │  Reference      │  ← 위치 정제 (iterative)                  │
│   │  Point Update   │                                          │
│   └─────────────────┘                                          │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

### 3.6 Prediction Heads

#### 3.6.1 Class Embed (Contrastive)
```python
class ContrastiveEmbed:
    def forward(self, hs, text_dict):
        # hs: (B, N, 256) - decoder output
        # text_emb: (B, L, 256) - text embeddings

        # 내적으로 유사도 계산
        res = torch.einsum("bnd,bld->bnl", hs, text_dict["encoded_text"])
        return res  # (B, N, L) - 각 쿼리와 각 토큰의 유사도
```

#### 3.6.2 BBox Embed (MLP)
```python
class MLP:
    def __init__(hidden_dim, hidden_dim, 4, 3):
        # 3-layer MLP: 256 → 256 → 256 → 4
        # 출력: (center_x, center_y, width, height)
```

### 3.7 Output 처리
```python
outputs = {
    "pred_logits": (B, 900, L),      # 각 쿼리의 텍스트 토큰별 점수
    "pred_boxes": (B, 900, 4),        # 예측 박스 (cx, cy, w, h)
    "pred_points": (B, 900, 2),       # 중심점만 추출 [:, :, :2]
    "img_embs": (B, 900, 256),        # 이미지 임베딩 (대조 학습용)
    "txt_embs": (B, L, 256),          # 텍스트 임베딩 (대조 학습용)
}
```

---

## 4. 네트워크 구성요소별 분석

### 4.1 Swin Transformer (Vision Backbone)

```
┌─────────────────────────────────────────────────────────────────┐
│                    SWIN TRANSFORMER                             │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│   Input Image (3, H, W)                                         │
│           │                                                     │
│           ▼                                                     │
│   ┌───────────────┐                                            │
│   │ Patch Embed   │  4×4 patches → 96 channels                 │
│   └───────┬───────┘                                            │
│           │                                                     │
│           ▼                                                     │
│   ┌───────────────┐                                            │
│   │ Stage 1       │  H/4 × W/4, 96-dim                         │
│   │ (2 blocks)    │  Window Attention + Shifted Window         │
│   └───────┬───────┘                                            │
│           │ Patch Merging (↓2)                                 │
│           ▼                                                     │
│   ┌───────────────┐                                            │
│   │ Stage 2       │  H/8 × W/8, 192-dim   ←── Output Level 1   │
│   │ (2 blocks)    │                                            │
│   └───────┬───────┘                                            │
│           │ Patch Merging (↓2)                                 │
│           ▼                                                     │
│   ┌───────────────┐                                            │
│   │ Stage 3       │  H/16 × W/16, 384-dim ←── Output Level 2   │
│   │ (6 blocks)    │                                            │
│   └───────┬───────┘                                            │
│           │ Patch Merging (↓2)                                 │
│           ▼                                                     │
│   ┌───────────────┐                                            │
│   │ Stage 4       │  H/32 × W/32, 768-dim ←── Output Level 3   │
│   │ (2 blocks)    │                                            │
│   └───────────────┘                                            │
│                                                                 │
│   * 본 프로젝트에서는 Frozen (학습되지 않음)                      │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

### 4.2 BERT (Text Encoder)

```
┌─────────────────────────────────────────────────────────────────┐
│                       BERT-base-uncased                         │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│   Input Text: "blue cars on the street."                        │
│           │                                                     │
│           ▼                                                     │
│   ┌───────────────┐                                            │
│   │ Tokenizer     │  [CLS] blue cars on the street . [SEP]     │
│   └───────┬───────┘                                            │
│           │                                                     │
│           ▼                                                     │
│   ┌───────────────┐                                            │
│   │ Embedding     │  Token + Position + Segment                │
│   │ Layer         │  → (L, 768)                                │
│   └───────┬───────┘                                            │
│           │                                                     │
│           ▼                                                     │
│   ┌───────────────┐                                            │
│   │ Transformer   │  12 layers                                 │
│   │ Encoder (×12) │  768-dim, 12 heads                         │
│   └───────┬───────┘                                            │
│           │                                                     │
│           ▼                                                     │
│   ┌───────────────┐                                            │
│   │ feat_map      │  Linear: 768 → 256                         │
│   │ (Projection)  │                                            │
│   └───────────────┘                                            │
│                                                                 │
│   Output: (B, L, 256) - L은 토큰 수                             │
│                                                                 │
│   * 본 프로젝트에서는 Frozen (학습되지 않음)                      │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

### 4.3 학습 가능한 파라미터

| 구성요소 | 학습 여부 | 파라미터 수 (대략) |
|----------|----------|-------------------|
| Swin Transformer | **Frozen** | ~28M |
| BERT | **Frozen** | ~110M |
| feat_map (Linear) | Trainable | 196K |
| Input Projection | Trainable | ~800K |
| Transformer Encoder | Trainable | ~12M |
| BiAttention Blocks | Trainable | ~6M |
| Cross-Attention Layer | Trainable | ~400K |
| Transformer Decoder | Trainable | ~12M |
| Prediction Heads | Trainable | ~300K |

---

## 5. 손실 함수 및 최적화

### 5.1 Hungarian Matcher

```
┌─────────────────────────────────────────────────────────────────┐
│                    HUNGARIAN MATCHING                           │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│   Predictions: P = {p_1, p_2, ..., p_900}                       │
│   Ground Truth: G = {g_1, g_2, ..., g_k}  (k개의 객체)           │
│                                                                 │
│   Cost Matrix C[i,j] 계산:                                       │
│                                                                 │
│   C[i,j] = α × C_class(p_i, g_j) + β × C_point(p_i, g_j)        │
│                                                                 │
│   where:                                                        │
│   - C_class = BCE(sigmoid(logits_i), labels_j)                  │
│   - C_point = ||point_i - point_j||_1  (L1 distance)            │
│   - α = 2 (class cost weight)                                   │
│   - β = 5 (point cost weight)                                   │
│                                                                 │
│   Hungarian Algorithm:                                           │
│   - scipy.optimize.linear_sum_assignment(C)                     │
│   - O(n³) complexity, but n=k (GT 개수)로 효율적                  │
│                                                                 │
│   Output: indices = [(pred_idx, gt_idx), ...]                   │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

### 5.2 손실 함수 상세

#### 5.2.1 Focal Loss (분류)

```python
def sigmoid_focal_loss(inputs, targets, alpha=0.25, gamma=2):
    """
    Focal Loss: FL(p_t) = -α_t × (1 - p_t)^γ × log(p_t)

    - p_t = p if y=1, else (1-p)
    - α: 클래스 불균형 보정 (positive/negative 가중치)
    - γ: 쉬운 샘플 down-weighting (hard example mining 효과)
    """
    prob = inputs.sigmoid()
    ce_loss = F.binary_cross_entropy(prob, targets, reduction="none")
    p_t = prob * targets + (1 - prob) * (1 - targets)
    loss = ce_loss * ((1 - p_t) ** gamma)

    if alpha >= 0:
        alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
        loss = alpha_t * loss

    # Caption size로 정규화 (캡션 길이에 따른 편향 방지)
    loss = loss.mean(dim=1).sum(dim=1) / caption_sizes
    return loss.mean()
```

**Weight: 5**

#### 5.2.2 L1 Loss (위치)

```python
def loss_point(outputs, targets, indices):
    """
    Point Localization Loss: L1 distance

    - 매칭된 예측-GT 쌍에 대해서만 계산
    - 정규화된 좌표 (0~1) 사용
    """
    src_points = outputs['pred_points'][matched_indices]  # (n_matched, 2)
    target_points = torch.cat([t['points'][i] for ...])   # (n_matched, 2)

    loss = F.l1_loss(src_points, target_points, reduction='none')
    return loss.sum() / num_points
```

**Weight: 1**

#### 5.2.3 Contrastive Loss (대조 학습)

```python
def contrastive_loss(img_embs, pos_txt_emb, neg_txt_embs):
    """
    Contrastive Loss: 이미지-텍스트 정렬

    - Positive: 같은 캡션의 텍스트 임베딩
    - Negative: 같은 이미지의 다른 캡션 임베딩
    - L2 정규화 후 코사인 유사도 계산
    """
    # L2 정규화
    img_embs = F.normalize(img_embs, p=2, dim=1)
    pos_txt_emb = F.normalize(pos_txt_emb, p=2, dim=1)
    neg_txt_embs = F.normalize(neg_txt_embs, p=2, dim=1)

    # 유사도 계산
    pos_sim = torch.mm(img_embs, pos_txt_emb.T)
    neg_sims = torch.mm(img_embs, neg_txt_embs.T)

    # BCE Loss
    pos_loss = F.binary_cross_entropy_with_logits(pos_sim, ones)
    neg_loss = F.binary_cross_entropy_with_logits(neg_sims, zeros)

    return (pos_loss + neg_loss) / 2
```

**Weight: 0.06**

### 5.3 총 손실 함수

```python
Total Loss = 5 × L_label + 1 × L_point + 0.06 × L_contrast
```

```
┌─────────────────────────────────────────────────────────────────┐
│                    LOSS COMBINATION                             │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│   ┌─────────────────┐                                          │
│   │   Focal Loss    │ × 5.0                                    │
│   │   (L_label)     │────┐                                     │
│   └─────────────────┘    │                                     │
│                          │                                      │
│   ┌─────────────────┐    │     ┌─────────────────┐             │
│   │    L1 Loss      │ × 1.0   │                  │             │
│   │   (L_point)     │────┼────▶│   Total Loss    │             │
│   └─────────────────┘    │     │                  │             │
│                          │     └─────────────────┘             │
│   ┌─────────────────┐    │                                     │
│   │ Contrastive Loss│ × 0.06                                   │
│   │  (L_contrast)   │────┘                                     │
│   └─────────────────┘                                          │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

### 5.4 평가 지표

#### 카운팅 성능
- **MAE (Mean Absolute Error)**: |예측 개수 - 실제 개수|의 평균
- **RMSE (Root Mean Squared Error)**: 큰 오차에 더 큰 페널티

#### 위치 추정 성능
```python
def calc_loc_metric(pred_boxes, gt_points):
    """
    Dynamic Distance Threshold:
    - threshold = sqrt(w² + h²) / 2.0 (median box의 대각선 절반)

    Hungarian 매칭 후:
    - TP: distance < threshold인 매칭 쌍
    - FP: 매칭되지 않은 예측
    - FN: 매칭되지 않은 GT

    Metrics:
    - Precision = TP / (TP + FP)
    - Recall = TP / (TP + FN)
    - F1 = 2 × P × R / (P + R)
    """
```

---

## 6. 이론적 근거

### 6.1 Swin Transformer 선택 이유

| 특성 | 설명 | 이점 |
|------|------|------|
| **Hierarchical Structure** | 다중 스케일 특징 맵 생성 | 다양한 크기의 객체 탐지 가능 |
| **Window Attention** | 지역적 윈도우 내에서만 attention | O(n²) → O(n) 복잡도 감소 |
| **Shifted Window** | 윈도우 간 정보 교환 | 전역적 맥락 유지 |
| **Pre-trained** | ImageNet-1K 사전 학습 | 적은 데이터로도 좋은 특징 추출 |

**이론적 배경:**
- Liu et al. (2021), "Swin Transformer: Hierarchical Vision Transformer using Shifted Windows"
- CNN의 지역성(locality)과 Transformer의 전역적 모델링 능력을 결합

### 6.2 BERT 선택 이유

| 특성 | 설명 | 이점 |
|------|------|------|
| **Bidirectional** | 양방향 문맥 이해 | 완전한 문장 의미 파악 |
| **Pre-trained** | 대규모 텍스트 코퍼스 학습 | 풍부한 언어 표현 |
| **Subword Tokenization** | WordPiece 토크나이저 | OOV(Out-of-Vocabulary) 문제 해결 |

**이론적 배경:**
- Devlin et al. (2019), "BERT: Pre-training of Deep Bidirectional Transformers"
- Masked Language Modeling으로 깊은 언어 이해 학습

### 6.3 Deformable Attention 선택 이유

```
┌─────────────────────────────────────────────────────────────────┐
│              STANDARD vs DEFORMABLE ATTENTION                   │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│   Standard Attention:           Deformable Attention:           │
│   ┌───────────────┐            ┌───────────────┐               │
│   │ ● ● ● ● ● ● ● │            │       ●       │               │
│   │ ● ● ● ● ● ● ● │            │     ●   ●     │               │
│   │ ● ● ● ● ● ● ● │            │   ●   Q   ●   │               │
│   │ ● ● ● Q ● ● ● │            │     ●   ●     │               │
│   │ ● ● ● ● ● ● ● │            │       ●       │               │
│   │ ● ● ● ● ● ● ● │            │               │               │
│   └───────────────┘            └───────────────┘               │
│   모든 위치에 attend            학습된 K개 위치만 attend          │
│   O(H×W)                       O(K) where K << H×W             │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

**이론적 배경:**
- Zhu et al. (2021), "Deformable DETR: Deformable Transformers for End-to-End Object Detection"
- 희소 어텐션으로 계산 효율성 향상
- 학습 가능한 샘플링 위치로 객체 형태에 적응

### 6.4 BiAttention (Vision-Language Fusion) 선택 이유

```
┌─────────────────────────────────────────────────────────────────┐
│              BIDIRECTIONAL ATTENTION                            │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│   Vision → Language:                                            │
│   - 텍스트가 관련 시각적 영역 정보를 수집                          │
│   - "red"라는 단어가 빨간 영역에 attention                        │
│                                                                 │
│   Language → Vision:                                            │
│   - 이미지 특징이 텍스트 의미를 조건으로 정제됨                     │
│   - "cars" 관련 영역이 강화됨                                     │
│                                                                 │
│   ┌───────────┐         ┌───────────┐                          │
│   │  Image    │ ◀──────▶│   Text    │                          │
│   │  Features │         │  Features │                          │
│   └───────────┘         └───────────┘                          │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

**이론적 배경:**
- Li et al. (2022), "Grounded Language-Image Pre-training"
- Cross-modal attention으로 세밀한 vision-language 정렬

### 6.5 Focal Loss 선택 이유

```python
# 클래스 불균형 문제 해결
# 900개 쿼리 중 실제 객체는 소수 → extreme foreground-background imbalance

Focal Loss = -α_t × (1 - p_t)^γ × log(p_t)

# γ = 2일 때:
# - p_t = 0.9 (쉬운 예제): (1-0.9)² = 0.01 → 100배 down-weight
# - p_t = 0.1 (어려운 예제): (1-0.1)² = 0.81 → 거의 원래 loss 유지
```

**이론적 배경:**
- Lin et al. (2017), "Focal Loss for Dense Object Detection"
- Hard example mining의 효과를 soft weighting으로 구현

### 6.6 Hungarian Matching 선택 이유

```
┌─────────────────────────────────────────────────────────────────┐
│              SET-BASED MATCHING                                 │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│   문제: 예측과 GT를 어떻게 대응시킬 것인가?                        │
│                                                                 │
│   NMS 기반 방법의 문제:                                          │
│   - 중복 예측 제거 시 정보 손실                                   │
│   - 하이퍼파라미터(IoU threshold) 의존                           │
│                                                                 │
│   Hungarian Matching의 장점:                                     │
│   - 최적의 one-to-one 매칭                                       │
│   - End-to-end 학습 가능                                         │
│   - NMS 불필요 (post-processing 간소화)                          │
│                                                                 │
│   알고리즘:                                                      │
│   1. 모든 (예측, GT) 쌍에 대해 cost 계산                          │
│   2. 총 cost를 최소화하는 할당 찾기                               │
│   3. 매칭된 쌍에 대해서만 loss 계산                               │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

**이론적 배경:**
- Carion et al. (2020), "End-to-End Object Detection with Transformers (DETR)"
- Set prediction 문제로 객체 탐지 재정의

### 6.7 Contrastive Learning 선택 이유

```
┌─────────────────────────────────────────────────────────────────┐
│              CONTRASTIVE LEARNING                               │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│   목적: 이미지-텍스트 임베딩 공간 정렬                            │
│                                                                 │
│   Positive Pair: (matched_img_emb, caption_emb)                │
│   → 유사도 높여야 함                                             │
│                                                                 │
│   Negative Pair: (matched_img_emb, other_caption_emb)          │
│   → 유사도 낮춰야 함                                             │
│                                                                 │
│        ┌─────────┐                                             │
│        │ Caption │ "blue cars"                                 │
│        │   Emb   │                                             │
│        └────┬────┘                                             │
│             │ ↑ pull                                           │
│             │                                                   │
│   ┌─────────┴─────────┐                                        │
│   │    Matched Img    │ (blue car tokens)                      │
│   │    Embeddings     │                                        │
│   └─────────┬─────────┘                                        │
│             │                                                   │
│             │ ↓ push                                           │
│        ┌────┴────┐                                             │
│        │  Other  │ "yellow buses"                              │
│        │ Caption │                                             │
│        └─────────┘                                             │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

**이론적 배경:**
- CLIP (Radford et al., 2021), "Learning Transferable Visual Models From Natural Language Supervision"
- 대조 학습으로 cross-modal 표현 정렬

### 6.8 Encoder/Backbone Freezing 이유

| 장점 | 설명 |
|------|------|
| **계산 효율성** | 대형 모델의 gradient 계산 불필요 |
| **과적합 방지** | 작은 데이터셋(REC-8K)에서 안정적 학습 |
| **사전 학습 지식 보존** | ImageNet/텍스트 코퍼스의 일반적 지식 유지 |
| **빠른 수렴** | 이미 좋은 특징 추출기로 시작 |

---

## 7. 데이터 흐름 다이어그램

### 7.1 단일 Forward Pass 상세 흐름

```
┌──────────────────────────────────────────────────────────────────────────────────┐
│                         DETAILED DATA FLOW                                       │
├──────────────────────────────────────────────────────────────────────────────────┤
│                                                                                  │
│  INPUT                                                                           │
│  ══════                                                                          │
│  Image: (B, 3, H, W)                    Caption: "blue cars on the street."     │
│       │                                        │                                 │
│       ▼                                        ▼                                 │
│  ┌─────────────────┐                    ┌─────────────────┐                     │
│  │ Swin Transformer│                    │    Tokenizer    │                     │
│  │    (Frozen)     │                    │   (BERT-base)   │                     │
│  └────────┬────────┘                    └────────┬────────┘                     │
│           │                                      │                               │
│           ▼                                      ▼                               │
│  Multi-Scale Features:                   Token IDs: (B, L)                      │
│  - Level 1: (B, 192, H/8, W/8)          [CLS, blue, cars, on, the, street, ., SEP]
│  - Level 2: (B, 384, H/16, W/16)                 │                               │
│  - Level 3: (B, 768, H/32, W/32)                 ▼                               │
│           │                              ┌─────────────────┐                     │
│           ▼                              │   BERT Encoder  │                     │
│  ┌─────────────────┐                    │    (Frozen)     │                     │
│  │ Input Projection│                    └────────┬────────┘                     │
│  │ (Conv 1×1 + GN) │                             │                               │
│  └────────┬────────┘                             ▼                               │
│           │                              Text Embeddings: (B, L, 768)            │
│           ▼                                      │                               │
│  Projected Features:                             ▼                               │
│  All levels: 256-dim                     ┌─────────────────┐                     │
│           │                              │   feat_map      │                     │
│           │                              │ (768 → 256 dim) │                     │
│           │                              └────────┬────────┘                     │
│           │                                      │                               │
│           ▼                                      ▼                               │
│  src_flatten: (B, Σ(h×w), 256)           encoded_text: (B, L, 256)              │
│  [Level 1 + Level 2 + Level 3]                   │                               │
│           │                                      │                               │
│           └──────────────┬───────────────────────┘                               │
│                          │                                                       │
│                          ▼                                                       │
│  ┌───────────────────────────────────────────────────────────────────┐          │
│  │                     TRANSFORMER ENCODER (×6)                       │          │
│  │  ┌─────────────────────────────────────────────────────────────┐  │          │
│  │  │ BiAttention Block                                           │  │          │
│  │  │  vision: (B, N, 256) ↔ text: (B, L, 256)                   │  │          │
│  │  └─────────────────────────────────────────────────────────────┘  │          │
│  │  ┌─────────────────────────────────────────────────────────────┐  │          │
│  │  │ Text Enhancer (Transformer Layer)                           │  │          │
│  │  │  Self-attention on text tokens                              │  │          │
│  │  └─────────────────────────────────────────────────────────────┘  │          │
│  │  ┌─────────────────────────────────────────────────────────────┐  │          │
│  │  │ Deformable Self-Attention                                   │  │          │
│  │  │  Multi-scale deformable attention on image features         │  │          │
│  │  └─────────────────────────────────────────────────────────────┘  │          │
│  └────────────────────────────┬──────────────────────────────────────┘          │
│                               │                                                  │
│                               ▼                                                  │
│  memory: (B, N, 256)          memory_text: (B, L, 256)                          │
│           │                          │                                           │
│           ▼                          │                                           │
│  ┌───────────────────────────────────│───────────────────────────────┐          │
│  │        TWO-STAGE PROPOSAL         │                               │          │
│  │  ┌────────────────────────────────┼───────────────────────────┐  │          │
│  │  │ enc_out_class_embed:           │                           │  │          │
│  │  │  Contrastive scoring with text │                           │  │          │
│  │  │  → topk_logits: (B, N)         │                           │  │          │
│  │  └────────────────────────────────┼───────────────────────────┘  │          │
│  │                 │                 │                               │          │
│  │                 ▼                 │                               │          │
│  │  Top-900 proposals selected       │                               │          │
│  │  topk_proposals: (B, 900)         │                               │          │
│  │                 │                 │                               │          │
│  │                 ▼                 │                               │          │
│  │  ┌────────────────────────────────┼───────────────────────────┐  │          │
│  │  │ split_tokens:                  │                           │  │          │
│  │  │  lower (90%): 810 tokens  ◀────│── subject text            │  │          │
│  │  │  higher (10%): 90 tokens ◀─────│── context text            │  │          │
│  │  └────────────────────────────────┼───────────────────────────┘  │          │
│  │                 │                 │                               │          │
│  │                 ▼                 │                               │          │
│  │  ┌────────────────────────────────┼───────────────────────────┐  │          │
│  │  │ CrossAttentionLayer:           │                           │  │          │
│  │  │  lower ← subject_text          │                           │  │          │
│  │  │  higher ← context_text         │                           │  │          │
│  │  │  lower ← higher                │                           │  │          │
│  │  └────────────────────────────────┼───────────────────────────┘  │          │
│  └───────────────────────────────────│───────────────────────────────┘          │
│                               │      │                                           │
│                               ▼      │                                           │
│  tgt: (B, 900, 256)   refpoint_embed: (B, 900, 4)                               │
│           │                          │                                           │
│           └──────────────┬───────────┘                                           │
│                          │                                                       │
│                          ▼                                                       │
│  ┌───────────────────────────────────────────────────────────────────┐          │
│  │                     TRANSFORMER DECODER (×6)                       │          │
│  │  For each layer:                                                   │          │
│  │  ┌─────────────────────────────────────────────────────────────┐  │          │
│  │  │ 1. Self-Attention: query ↔ query                            │  │          │
│  │  │    (object queries 간 상호작용)                              │  │          │
│  │  └─────────────────────────────────────────────────────────────┘  │          │
│  │  ┌─────────────────────────────────────────────────────────────┐  │          │
│  │  │ 2. Text Cross-Attention: query → text                       │  │          │
│  │  │    (텍스트 조건화)                                          │  │          │
│  │  └─────────────────────────────────────────────────────────────┘  │          │
│  │  ┌─────────────────────────────────────────────────────────────┐  │          │
│  │  │ 3. Deformable Cross-Attention: query → memory               │  │          │
│  │  │    (이미지 특징에서 정보 수집)                               │  │          │
│  │  └─────────────────────────────────────────────────────────────┘  │          │
│  │  ┌─────────────────────────────────────────────────────────────┐  │          │
│  │  │ 4. FFN: query transformation                                │  │          │
│  │  └─────────────────────────────────────────────────────────────┘  │          │
│  │  ┌─────────────────────────────────────────────────────────────┐  │          │
│  │  │ 5. Reference Point Update: iterative refinement             │  │          │
│  │  │    ref_new = sigmoid(ref_old + Δref)                        │  │          │
│  │  └─────────────────────────────────────────────────────────────┘  │          │
│  └────────────────────────────┬──────────────────────────────────────┘          │
│                               │                                                  │
│                               ▼                                                  │
│  hs: (B, 900, 256)    references: (B, 900, 4)                                   │
│           │                   │                                                  │
│           ▼                   ▼                                                  │
│  ┌─────────────────┐  ┌─────────────────┐                                       │
│  │  class_embed    │  │   bbox_embed    │                                       │
│  │ (Contrastive)   │  │     (MLP)       │                                       │
│  └────────┬────────┘  └────────┬────────┘                                       │
│           │                    │                                                 │
│           ▼                    ▼                                                 │
│  pred_logits: (B, 900, L)    pred_boxes: (B, 900, 4)                            │
│                                    │                                             │
│                                    ▼                                             │
│                            pred_points: (B, 900, 2)                              │
│                            [center_x, center_y]                                  │
│                                                                                  │
│  OUTPUT                                                                          │
│  ══════                                                                          │
│  {                                                                               │
│    "pred_logits": (B, 900, L),    # 텍스트 토큰별 유사도                         │
│    "pred_boxes": (B, 900, 4),      # (cx, cy, w, h)                              │
│    "pred_points": (B, 900, 2),     # (cx, cy)                                    │
│    "img_embs": (B, 900, 256),      # 이미지 임베딩                               │
│    "txt_embs": (B, L, 256),        # 텍스트 임베딩                               │
│    "token_masks": (B, L)           # 속성 토큰 마스크                            │
│  }                                                                               │
│                                                                                  │
└──────────────────────────────────────────────────────────────────────────────────┘
```

### 7.2 학습 루프 상세 흐름

```
┌──────────────────────────────────────────────────────────────────────────────────┐
│                         TRAINING LOOP DETAIL                                     │
├──────────────────────────────────────────────────────────────────────────────────┤
│                                                                                  │
│  for epoch in range(15):                                                         │
│      │                                                                           │
│      ▼                                                                           │
│  ┌────────────────────────────────────────────────────────────────┐             │
│  │  for images, captions, shapes, img_caps in train_loader:       │             │
│  │      │                                                         │             │
│  │      ▼                                                         │             │
│  │  ┌──────────────────────────────────────────────────────────┐ │             │
│  │  │  Data Preparation                                        │ │             │
│  │  │  - Flatten captions: [[c1,c2], [c3]] → [c1, c2, c3]     │ │             │
│  │  │  - Duplicate images per caption                          │ │             │
│  │  │  - mask_bi: [0, 0, 1] (image index for each caption)    │ │             │
│  │  └──────────────────────────────────────────────────────────┘ │             │
│  │      │                                                         │             │
│  │      ▼                                                         │             │
│  │  optimizer.zero_grad()                                         │             │
│  │      │                                                         │             │
│  │      ▼                                                         │             │
│  │  outputs = model(images, captions)                             │             │
│  │      │                                                         │             │
│  │      ▼                                                         │             │
│  │  ┌──────────────────────────────────────────────────────────┐ │             │
│  │  │  Target Preparation (prepare_targets)                    │ │             │
│  │  │  - gt_points: normalize by image size → (0~1)           │ │             │
│  │  │  - gt_logits: 1 for valid text tokens, 0 for padding    │ │             │
│  │  │  - caption_size: number of valid tokens                  │ │             │
│  │  └──────────────────────────────────────────────────────────┘ │             │
│  │      │                                                         │             │
│  │      ▼                                                         │             │
│  │  loss_dict = criterion(outputs, targets, mask_bi)              │             │
│  │      │                                                         │             │
│  │      │  ┌─────────────────────────────────────────────────┐   │             │
│  │      │  │  Inside SetCriterion.forward():                 │   │             │
│  │      │  │                                                  │   │             │
│  │      │  │  1. indices = matcher(outputs, targets)          │   │             │
│  │      │  │     - Hungarian matching                         │   │             │
│  │      │  │     - Returns: [(pred_idx, gt_idx), ...]         │   │             │
│  │      │  │                                                  │   │             │
│  │      │  │  2. loss_label = focal_loss(pred_logits, gt)     │   │             │
│  │      │  │     - For all queries (matched + unmatched)      │   │             │
│  │      │  │     - Normalized by caption size                 │   │             │
│  │      │  │                                                  │   │             │
│  │      │  │  3. loss_point = L1(pred_points, gt_points)      │   │             │
│  │      │  │     - Only for matched pairs                     │   │             │
│  │      │  │                                                  │   │             │
│  │      │  │  4. loss_contrast = contrastive(img, txt)        │   │             │
│  │      │  │     - Matched img tokens vs pos/neg text         │   │             │
│  │      │  └─────────────────────────────────────────────────┘   │             │
│  │      │                                                         │             │
│  │      ▼                                                         │             │
│  │  loss = 5×loss_label + 1×loss_point + 0.06×loss_contrast       │             │
│  │      │                                                         │             │
│  │      ▼                                                         │             │
│  │  loss.backward()                                               │             │
│  │  optimizer.step()                                              │             │
│  │      │                                                         │             │
│  │      ▼                                                         │             │
│  │  ┌──────────────────────────────────────────────────────────┐ │             │
│  │  │  Inference & Metrics (threshold function)                │ │             │
│  │  │  - Filter predictions by TEXT_THRESHOLD (0.25)           │ │             │
│  │  │  - Calculate MAE, RMSE, Precision, Recall, F1            │ │             │
│  │  └──────────────────────────────────────────────────────────┘ │             │
│  └────────────────────────────────────────────────────────────────┘             │
│      │                                                                           │
│      ▼                                                                           │
│  Validation & Model Selection                                                    │
│  - Save best model based on val F1 score                                         │
│                                                                                  │
└──────────────────────────────────────────────────────────────────────────────────┘
```

---

## 8. 핵심 하이퍼파라미터 요약

| 카테고리 | 파라미터 | 값 | 설명 |
|----------|----------|-----|------|
| **모델** | hidden_dim | 256 | 트랜스포머 차원 |
| | num_queries | 900 | 객체 쿼리 수 |
| | num_feature_levels | 4 | 멀티스케일 레벨 |
| | enc_layers | 6 | 인코더 레이어 수 |
| | dec_layers | 6 | 디코더 레이어 수 |
| | nheads | 8 | 어텐션 헤드 수 |
| **학습** | batch_size | 1 | 배치 크기 |
| | lr | 1e-5 | 학습률 |
| | epochs | 15 | 에폭 수 |
| | weight_decay | 0.0001 | L2 정규화 |
| **손실** | loss_label_weight | 5 | Focal loss 가중치 |
| | loss_point_weight | 1 | L1 loss 가중치 |
| | loss_contrast_weight | 0.06 | 대조 loss 가중치 |
| | focal_alpha | 0.25 | Focal loss α |
| | focal_gamma | 2 | Focal loss γ |
| **추론** | TEXT_THRESHOLD | 0.25 | 예측 필터링 임계값 |

---

## 9. 결론

이 프로젝트는 **Vision-Language Understanding**의 최신 기법들을 결합하여 Referring Expression Counting 태스크를 수행합니다:

1. **사전 학습된 백본 활용**: Swin Transformer (시각) + BERT (언어)를 동결하여 일반화된 특징 추출

2. **효율적인 어텐션**: Deformable Attention으로 고해상도 이미지에서도 효율적 처리

3. **양방향 모달리티 융합**: BiAttention으로 시각-언어 정보의 상호 정제

4. **세밀한 조건화**: Subject/Context 분리로 더 정교한 텍스트 조건 처리

5. **Set-based 학습**: Hungarian Matching으로 NMS 없는 end-to-end 학습

6. **다중 손실 함수**: Focal Loss + L1 Loss + Contrastive Loss의 조합으로 다양한 측면에서 학습
