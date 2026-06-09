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
    --llm_model gpt-4o-mini --persona_eval_size 30
```

W&B에 결과를 남기려면 `--wandb`를 추가합니다.

주요 옵션:

| 플래그 | 기본값 | 설명 |
|--------|--------|------|
| `--llm_model` | gpt-4o-mini | 페르소나에 쓸 OpenAI 모델 |
| `--llm_temperature` | 0.7 | LLM 샘플링 온도 (재현성 원하면 0) |
| `--persona_eval_size` | 30 | 평가 튜플 수 상한 (LLM 호출 비용 제어) |
| `--rec_accept_utility` | 7 | 페르소나가 추천을 수락하는 최소 utility(0~10) |
| `--persona_top_k` | 8 | 페르소나 카드에 쓰는 이력 카테고리 수 |
| `--persona_verbose_num` | 5 | 앞 N개 튜플의 페르소나/발화를 출력 |

Persona-SR(@5/10/15)과 함께 rule-vs-LLM divergence 메트릭(feature/rec 불일치율 등)이 보고됩니다. 자세한 시뮬레이터 구조는 [persona/README.md](persona/README.md)를 참고하세요.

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
- `evaluate.py`, `RL/RL_evaluate.py`: 학습된 agent의 SR@5/10/15, AvgT, Rank 등을 평가합니다.
- `evaluate_persona.py`, `persona/`: LLM 페르소나 시뮬레이터로 평가하는 진입점과 패키지입니다 (학습 무관, 평가 전용). 구조는 `persona/README.md` 참고.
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
