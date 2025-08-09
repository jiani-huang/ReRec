## ReRec: Reasoning-Augmented LLM-based Recommendation Assistant via Reinforcement Fine-tuning

ReRec is a training framework for building reasoning-augmented LLM recommendation assistants for complex, real-world queries. Under the Reinforcement Fine-tuning paradigm, ReRec tailors reward signals and advantage estimation to recommendation goals, and proposes an online curriculum scheduler for stability and efficiency.

- **Dual-Graph Enhanced Reward Shaping**: Integrates recommendation metrics (e.g., NDCG@K) with query and preference alignment to provide fine-grained rewards.
- **Reasoning-aware Advantage Estimation (RAEE)**: Decomposes the model’s reasoning chain and penalizes incorrect steps to improve reasoning quality.
- **Online Curriculum Scheduler**: Dynamically measures sample difficulty to steadily improve the policy.

![Method](assets/method.png)



## Installation & Environment

- Recommended: Linux + NVIDIA GPUs (CUDA >= 12.4, cuDNN >= 9.8.0)
- Python 3.10

```bash
conda create -n rerec python==3.10 -y
conda activate rerec
pip install --no-deps -e .
```


## Data Preparation

We use Parquet files, for example:
```
data/book_train.parquet
data/book_test.parquet
```


## Training

We rely on Hydra configs and Ray/FSDP backend. Use the provided script or customize with overrides.

- Quick start
  - Edit `train.sh` (model path, data paths, W&B, etc.), then run:
  ```bash
  bash scripts/train.sh
  ```
  - Equivalent core command:
  ```bash
  python -m verl.trainer.main_ppo \
    data.train_files=data/book_train.parquet \
    data.val_files=data/book_test.parquet \
    actor_rollout_ref.model.path=models/Qwen2.5-3B-Instruct \
    actor_rollout_ref.rollout.name=vllm \
    trainer.project_name=YourProject \
    trainer.experiment_name=YourExp \
    trainer.n_gpus_per_node=2 \
    trainer.nnodes=1
  ```
  - Useful overrides (see `train.sh`):
    - `algorithm.adv_estimator=raee`: enable Reasoning-aware Advantage Estimation
    - `reward_model.reward_manager=raee` and `custom_reward_function.*`: combine multi-source rewards / custom functions (see `verl/utils/reward_score/rec.py` for recommendation tasks)
    - `trainer.curriculum_learning.enable=True`: enable Online Curriculumn Scheduler


## Merging & Exporting Models (FSDP/Megatron -> HF)

If you trained with FSDP or Megatron backends, checkpoints are sharded. Merge them into a HuggingFace-compatible directory for downstream inference (e.g., vLLM/SGLang):
```bash
# FSDP
python scripts/model_merger.py merge \
  --backend fsdp \
  --local_dir checkpoints/.../global_step_xxx/actor \
  --target_dir models/your_hf_model

# Megatron
python scripts/model_merger.py merge \
  --backend megatron --tie-word-embedding \
  --local_dir checkpoints/.../global_step_xxx/actor \
  --target_dir models/your_hf_model
```


## Inference / Generation

For quick inference with vLLM, point `--model_path` to a merged HF model directory (e.g., `models/your_hf_model`) and provide a Parquet dataset. The script will batch requests, save per-batch results, and then merge them into the final file:
```bash
python scripts/predict.py \
  --model_path models/your_hf_model \
  --data_path data/movie_test_w_and_wo_history.parquet \
  --output_path predictions/preds.json \
  --batch_dir predictions/batches \
  --max_tokens 2048 --batch_size 1024 --include_prompts --clean_batch_files
```


## Offline Evaluation

Evaluate predictions using recommendation metrics (e.g., NDCG@K). The input should contain a `prediction` column, and optionally `reward_model.ground_truth` for reference labels:
```bash
python scripts/eval.py --pred_path predictions/preds.json
```


## Project Structure (Essentials)
- `scripts/`
  - `train.sh`: example training launcher (Hydra overrides)
  - `predict.py`: simple vLLM inference + batch merge
  - `eval.py`: offline evaluation (e.g., NDCG@K)
  - `model_merger.py`: merge/export sharded checkpoints (FSDP/Megatron)
- `verl/trainer/`
  - `main_ppo.py`: RFT main entry (Ray/FSDP/Megatron + vLLM/SGLang rollout)
  - `config/*.yaml`: default configs (override via Hydra)
- `verl/utils/dataset/`
  - `rl_dataset.py`: RLHF/RFT data pipeline (chat templates, filtering, left padding, SP)
  - `sft_dataset.py` / `multiturn_sft_dataset.py`: SFT and multi-turn SFT data
- `verl/utils/reward_score/`
  - `rec.py`: recommendation rewards & metrics (`recommendation_reward`, `diversity_reward`, etc.)
- `verl/workers/rollout/`
  - `vllm_rollout/`, `sglang_rollout/`: inference engine integrations


## FAQ
- **Out of memory / CUDA OOM**
  - Reduce `actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu`
  - Enable `enable_gradient_checkpointing=True`, `use_remove_padding=True`
- **Ray stalls / insufficient CPU**
  - Add `ray_init.num_cpus=<N>` or reduce parallelism/batch size
- **vLLM version conflicts**
  - Use pinned versions from the install script; align flash-attn/flashinfer versions
- **W&B logging issues**
  - Ensure `WANDB_API_KEY` and `WANDB_ENTITY` are exported




