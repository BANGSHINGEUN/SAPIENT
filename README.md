# SAPIENT

Implementation of "SAPIENT: Mastering Multi-turn Conversational Recommendation with Strategic Planning and Monte Carlo Tree Search".

이 레포는 CUDA가 있는 GPU 환경에서 실행하는 것을 기준으로 합니다. DGL도 CPU build가 아니라 CUDA GPU build를 사용한다고 가정합니다.

## Installation

Python 3.10 conda 환경 `SA` 기준입니다.

```bash
conda activate SA
conda install -y pip
hash -r
conda install -c conda-forge cudatoolkit=11.7
pip install -r requirements.txt
```

`requirements.txt`에는 PyTorch CUDA 12.1 wheel과 DGL CUDA 11.7 wheel이 고정되어 있습니다.

```text
torch==2.3.0+cu121
dgl-cu117==0.9.1.post1
easydict==1.13
ipdb==0.13.13
numpy==1.26.4
tqdm==4.66.2
wandb==0.27.0
python-dotenv==1.2.2
```

W&B를 사용할 경우 `.env`에 API key를 넣습니다. `.env`는 git에 올리지 않습니다. persona 평가(`evaluate_persona.py`)를 돌리려면 `OPENAI_API_KEY`도 필요합니다.

```env
WANDB_API_KEY=your_api_key
WANDB_PROJECT=SAPIENT
WANDB_ENTITY=
WANDB_MODE=online
WANDB_NAME=
OPENAI_API_KEY=your_openai_api_key
```

## Run

학습 실행:

```bash
python RL_model.py --data_name LAST_FM_STAR --gpu 0
```

W&B logging을 켜서 학습하려면 `--wandb`를 추가합니다.

```bash
python RL_model.py --data_name LAST_FM_STAR --gpu 0 --wandb
```

사용 가능한 dataset 이름:

```text
LAST_FM_STAR
YELP_STAR
BOOK
MOVIE
```

학습된 checkpoint 평가:

```bash
python evaluate.py --data_name LAST_FM_STAR --load_rl_epoch <epoch> --gpu 0
```

평가 결과도 W&B에 남기려면 `--wandb`를 추가합니다.

```bash
python evaluate.py --data_name LAST_FM_STAR --load_rl_epoch <epoch> --gpu 0 --wandb
```

W&B에는 학습 loss, SR@5/10/15, 평균 turn, rank, reward, replay memory size, ask/recommend action ratio, optimizer update 수와 평가 metric이 기록됩니다.

### Persona evaluation (LLM 시뮬레이터)

학습된 checkpoint를 결정론적 oracle 대신 **LLM 페르소나 유저** 상대로 평가합니다. `OPENAI_API_KEY`가 `.env`에 있어야 하며, 현재 **YELP_STAR**만 지원합니다.

```bash
python evaluate_persona.py --data_name YELP_STAR --load_rl_epoch <epoch> --gpu 0 \
    --llm_model gpt-5-nano --persona_eval_size 10 --persona_verbose_num 10 --user_split
```

- `--user_split`을 주면 **held-out test 유저(`persona_user_split.json`의 `test_users`)에서만** 평가합니다. persona post-training 모델은 학습/평가 유저가 겹치면 누수가 되므로 평가 시 이 옵션을 켜야 합니다.
- persona post-training으로 저장한 체크포인트를 평가하려면 `--load_filename`을 지정합니다. 예: `--load_filename train-data-YELP_STAR-persona --load_rl_epoch 110`.
- `gpt-5`/`o`-계열 모델이면 LLM client가 `reasoning_effort="minimal"`을 자동으로 보내 호출 지연을 크게 줄입니다(accept/reject 분류엔 충분). `gpt-4o-mini` 등에는 영향 없음.
- W&B에 결과를 남기려면 `--wandb`를 추가합니다.

주요 옵션:

| 플래그 | 기본값 | 설명 |
|--------|--------|------|
| `--llm_model` | gpt-4o-mini | 페르소나에 쓸 OpenAI 모델 (권장: `gpt-5-nano`) |
| `--load_filename` | `train-data-{data}` | 불러올 체크포인트 파일명 (persona 모델 평가 시 지정) |
| `--user_split` | off | held-out test 유저에서만 평가 (누수 방지) |
| `--persona_eval_size` | 30 | 평가 튜플 수 상한 (LLM 호출 비용 제어) |
| `--persona_verbose_num` | 5 | 앞 N개 튜플만 대화/페르소나 카드를 로깅 (나머지는 헤더만; 지표는 전부 집계) |
| `--rec_accept_utility` | 7 | 페르소나가 추천을 수락하는 최소 utility(0~10) |
| `--persona_top_k` | 8 | 페르소나 카드에 쓰는 이력 카테고리 수 |
| `--persona_cache` | on | `(user, p0)`별 페르소나 **카드** 캐싱 (중복 LLM 호출 제거) |
| `--persona_verbose` | on | 턴별 대화 + 2차 발화 LLM 호출 (끄면 빠름) |
| `--cache_decisions` | off | 페르소나 **결정(ask/rec 응답)**을 프롬프트 단위로 캐싱 → 같은 대화맥락엔 같은 답 (결정론적 페르소나). 학습 때 쓴 값과 맞추면 reward 재현 가능 |
| `--deadend_penalty` | (없음→until_T=-0.3) | 후보 소진(dead-end) 종료 시 보상. **reward 지표에만 영향**(SR은 무관). 학습 때 쓴 값과 동일하게 줘야 reward 비교가 공정 (음수는 `=`로: `--deadend_penalty=-1.0`) |

Persona-SR(@5/10/15), 평균 turn, reward, **dead-end 비율(`persona/deadend_rate`)**, rule-vs-LLM divergence 메트릭(feature/rec 불일치율 등)이 보고됩니다. 매 평가의 전체 대화는 `logs/persona_eval_*.log`에도 저장됩니다. 자세한 시뮬레이터 구조는 [persona/README.md](persona/README.md)를 참고하세요.

### Persona post-training (LLM 환경에서 RL 학습)

`train_persona.py`는 SAPIENT의 DQN+MCTS 학습 루프를 그대로 쓰되, 규칙기반 oracle 환경 대신 **LLM 페르소나 환경**(`RL/env_llm_persona.py`)에서 에이전트를 학습합니다. 기존 baseline 체크포인트에서 **이어서(post-training)** 학습하거나 **처음부터(from scratch)** 학습할 수 있습니다.

```bash
# baseline epoch 100에서 이어서 post-training (별도 파일명으로 저장)
python train_persona.py --data_name YELP_STAR --gpu 0 \
    --load_rl_epoch 100 --max_steps 150 \
    --sample_times 20 --num_rollouts 5 --eval_num 5 --save_num 5 \
    --llm_model gpt-5-nano --persona_eval_size 10 \
    --wandb --wandb_run_name persona_train

# 처음부터(random init) 학습: --load_rl_epoch 0, 저장 파일명 분리
python train_persona.py --data_name YELP_STAR --gpu 0 \
    --load_rl_epoch 0 --max_steps 60 \
    --sample_times 20 --num_rollouts 5 --eval_num 5 --save_num 5 \
    --save_suffix=-persona-scratch \
    --llm_model gpt-5-nano --persona_eval_size 10 \
    --wandb --wandb_run_name persona_scratch
```

핵심 동작:

- **체크포인트 분리**: `--load_filename`(기본 `train-data-{data}`)에서 로드하고, `--save_suffix`(기본 `-persona`)를 붙인 파일명으로 저장합니다. 따라서 baseline `train-data-YELP_STAR-epoch-100.tar`는 절대 덮어쓰지 않습니다. `--load_rl_epoch 0`이면 로드를 건너뛰어 random init(그래프 임베딩은 사전학습 transe 사용)부터 학습합니다.
- **train/test user 분리**: 시작 시 `persona_user_split.py`로 유저를 disjoint하게 나눠 학습은 `train_users`로만, 학습 중 eval은 `test_users`로만 수행합니다. 같은 페르소나가 학습/평가에 겹치지 않습니다(`--test_user_frac`, `--split_seed`).
- **LLM 비용 최적화**: 학습 중에는 페르소나 카드 캐싱(`--persona_cache`, 기본 on)과 발화/print 비활성(`--persona_verbose` 기본 off)으로 LLM 호출을 줄입니다. `gpt-5` 계열은 `reasoning_effort="minimal"` 자동 적용.
- **dead-end 처리**: 페르소나가 추천을 계속 거부해 후보 풀이 비면(dead-end), 같은 아이템을 max_turn까지 반복 추천하지 않고 에피소드를 **즉시 종료**합니다 (`RL/env_llm_persona.py`, persona 전용 — baseline 무영향). 종료 보상은 기본 `until_T`(-0.3, max_turn 실패와 동급)이며 `--deadend_penalty`로 조절합니다.
- **결정 캐싱(`--cache_decisions`, 기본 off)**: 페르소나 LLM 응답을 (페르소나+대화맥락+행동) 프롬프트 단위로 캐싱하면, 한 user의 MCTS rollout들이 **같은 경로엔 같은 보상**을 받습니다. → rollout 간 보상 차이가 LLM 샘플링 노이즈가 아니라 **순수 행동 품질**이 되어 정책(ranking) 학습 신호가 안정화되고, 중복 API 호출도 사라집니다. (stochastic 페르소나에서 MCTS 트리/정책이 흔들리는 문제 완화)
- **W&B**: 일반 학습 지표에 더해 `train/deadend_ratio`(후보 소진으로 종료된 에피소드 비율)와 매 eval의 persona 지표(`persona/sr*`, `persona/deadend_rate` 등)가 기록됩니다.

주요 옵션:

| 플래그 | 기본값 | 설명 |
|--------|--------|------|
| `--load_rl_epoch` | 100 | 이어서 학습할 체크포인트 epoch (`0`이면 from scratch) |
| `--load_filename` | `train-data-{data}` | 로드 파일명 |
| `--save_suffix` | `-persona` | 저장 파일명 접미사 (`=` 형태로 전달: `--save_suffix=-persona-scratch`) |
| `--max_steps` | 110 | 마지막 epoch 번호 (`load_rl_epoch+1`부터 학습) |
| `--sample_times` | 20 | epoch당 에피소드 수 (LLM 비용상 작게) |
| `--num_rollouts` | 5 | 유저당 MCTS rollout 수 |
| `--eval_num` / `--save_num` | 1 | eval / 저장 주기(epoch) |
| `--persona_eval_size` | 30 | 학습 중 eval 튜플 수 |
| `--cache_decisions` | off | 페르소나 결정 캐싱 → MCTS 보상 안정화 + API 절약 |
| `--deadend_penalty` | (없음→until_T=-0.3) | dead-end 종료 보상 (음수는 `=`로 전달) |
| `--test_user_frac` / `--split_seed` | 0.2 / 0 | train/test 유저 분할 비율·시드 |

### SLURM (sbatch)

GPU 클러스터용 sbatch 스크립트가 준비돼 있습니다. `conda activate SA` + `PYTHONUNBUFFERED=1`을 설정하고 위 명령을 실행합니다.

```bash
sbatch -p P2 --exclude=<bad-node> run_train_persona.sbatch              # post-training (dead-end -0.3)
sbatch -p P2 --exclude=<bad-node> run_train_persona_scratch.sbatch      # from scratch
sbatch -p P2 --exclude=<bad-node> run_train_persona_dp1.sbatch          # post-training, dead-end -1.0
sbatch -p P2 --exclude=<bad-node> run_train_persona_scratch_dp1.sbatch  # from scratch, dead-end -1.0
sbatch -p P2 --exclude=<bad-node> run_train_persona_cache.sbatch        # post-training, --cache_decisions
sbatch -p P2 --exclude=<bad-node> run_eval_persona.sbatch               # persona eval (--user_split)
```

각 스크립트는 `--save_suffix`/`--wandb_run_name`이 달라 체크포인트 파일명과 W&B run이 분리되므로 **동시에 돌려도 충돌 없이 A/B 비교**할 수 있습니다 (예: dead-end 페널티 -0.3 vs -1.0, decision 캐싱 on/off).

- 로그: `logs/<job>_<jobid>.out`(대화/진행), `logs/<job>_<jobid>.err`(tqdm/wandb). 대화 전체는 `logs/persona_eval_*.log`.
- SLURM 환경에선 `train_persona.py`/`evaluate_persona.py`가 SLURM이 할당한 `CUDA_VISIBLE_DEVICES`를 존중합니다(덮어쓰지 않음).

sampling 병목을 확인하려면 `--profile`을 추가합니다.

```bash
python RL_model.py --data_name MOVIE --gpu 0 --wandb --profile --max_steps 1 --sample_times 20 --num_rollouts 5 --eval_num 999 --save_num 999
```

`--profile`은 학습 로직을 바꾸지 않고 `env.step`, `_item_score`, `_get_state`, action 선택, optimizer update 등에 걸린 시간을 W&B와 console에 기록합니다.

## Code Structure

- `RL_model.py`: 학습 진입점입니다. 환경, graph encoder, agent를 만들고 MCTS 기반 trajectory를 수집해 학습합니다.
- `RL/env_multi_choice_question.py`: 대화형 추천 환경입니다. 사용자 상태를 초기화하고 feature 질문/item 추천 action에 대한 reward와 다음 state를 만듭니다.
- `agent.py`: DQN 기반 agent입니다. 질문할 feature와 추천할 item을 선택하고 replay memory로 학습합니다.
- `multi_interest.py`: DGL 기반 graph encoder입니다. user/item/feature graph와 대화 state를 embedding으로 변환합니다.
- `construct_graph.py`: `kg.pkl`에서 DGL heterograph를 생성합니다.
- `utils.py`: dataset, kg, embedding, checkpoint 경로와 load/save 유틸리티를 정의합니다.
- `evaluate.py`, `RL/RL_evaluate.py`: 학습된 agent의 SR@5/10/15, AvgT, Rank 등을 평가합니다 (규칙기반 oracle).
- `evaluate_persona.py`, `persona/`: LLM 페르소나 시뮬레이터로 평가하는 진입점과 패키지입니다. 구조는 `persona/README.md` 참고.
- `train_persona.py`: LLM 페르소나 환경에서 RL을 학습(post-training / from scratch)하는 진입점입니다. `RL_model.py`의 학습 루프를 재사용하고 환경만 교체합니다.
- `RL/env_llm_persona.py`: `MultiChoiceRecommendEnv`를 상속한 페르소나 학습/평가 환경입니다. accept/reject 판단을 LLM 시뮬레이터에 위임하고, `allowed_users`로 train/test 유저를 필터링하며, 후보 소진(dead-end) 시 에피소드를 조기 종료합니다.
- `RL/RL_evaluate_persona.py`: 페르소나 환경 평가 루프(`dqn_evaluate_persona`)입니다. `allowed_users`로 평가 유저를 제한합니다.
- `persona/llm_client.py`: 페르소나용 OpenAI JSON 클라이언트입니다. `gpt-5` 계열 `reasoning_effort` 자동 적용과 프롬프트 단위 결정 캐싱(`cache_decisions`)을 지원합니다.
- `persona_user_split.py`: 유저를 train/test로 disjoint하게 나눠 `tmp/<data>/persona_user_split.json`에 저장합니다 (재현 가능, 누수 방지).
- `verify_persona/`: 페르소나 파이프라인 오프라인 검증 스위트입니다 (`python verify_persona/run_all.py`, API/GPU 불필요). `check_6`은 dead-end 처리·last-turn 동작을 검증합니다.
- `run_train_persona*.sbatch`, `run_eval_persona.sbatch`: SLURM 제출 스크립트입니다 (A/B 변형: `_scratch`, `_dp1`, `_cache` 등).
- `graph_init.py`, `Graph_generate/`: dataset과 knowledge graph 전처리 코드입니다.
- `efficiency/`: SAPIENT-e 구현입니다.

## Data

전처리된 데이터와 embedding은 아래 경로를 사용합니다.

```text
data/<dataset>/
tmp/<dataset>/dataset.pkl
tmp/<dataset>/kg.pkl
tmp/<dataset>/embeds/transe.pkl
```

새로 전처리할 때는 다음 명령을 사용합니다.

```bash
python graph_init.py --data_name <LAST_FM_STAR|YELP_STAR|BOOK|MOVIE>
```
