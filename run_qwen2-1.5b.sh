set -x

project_name='DAPO'
exp_name='GRPO-Qwen2.5-1.5B-Test'

adv_estimator=grpo

use_kl_in_reward=False
use_kl_loss=False

clip_ratio_low=0.2
clip_ratio_high=0.28

max_prompt_length=512
max_response_length=1024


train_prompt_bsz=1024
n_resp_per_prompt=4
ppo_max_token_len_per_gpu=10240
enable_gradient_checkpointing=True

# Ray
NNODES=1
# Paths
BASE_DIR=$(cd "$(dirname "$0")"; pwd)
CORERL_DIR=${BASE_DIR}
RAY_DATA_HOME=${CORERL_DIR}
MODEL_PATH="/root/autodl-fs/models/Qwen2.5-1.5B-Instruct" #换成本地的模型
TRAIN_FILE="/root/autodl-fs/gsm8k/train.parquet" #换成本地的训练集
TEST_FILE="/root/autodl-fs/gsm8k/test.parquet" #换成本地的测试集
CKPTS_DIR=${RAY_DATA_HOME}/ckpts/${project_name}/${exp_name}
export TENSORBOARD_DIR=${CKPTS_DIR}/tensorboard
rm -rf ${CKPTS_DIR} #删除旧的训练结果，不愿意的话可以更改CKPTS_DIR
mkdir -p ${CKPTS_DIR}
mkdir -p ${TENSORBOARD_DIR}
# Algorithm
temperature=1.0
top_p=1.0
top_k=-1 # 0 for HF rollout, -1 for vLLM rollout

# Mathematically equivalent
use_dynamic_bsz=True
offload=True
cd ${CORERL_DIR}

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=${adv_estimator} \
    data.train_files="${TRAIN_FILE}" \
    data.val_files="${TEST_FILE}" \
    data.prompt_key=prompt \
    data.truncation='error' \
    data.max_prompt_length=${max_prompt_length} \
    data.max_response_length=${max_response_length} \
    data.train_batch_size=${train_prompt_bsz} \
    actor_rollout_ref.model.path=${MODEL_PATH} \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.optim.weight_decay=0.1 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=${enable_gradient_checkpointing} \
    actor_rollout_ref.actor.ppo_mini_batch_size=${train_prompt_bsz} \
    actor_rollout_ref.actor.use_kl_loss=${use_kl_loss}  \
    actor_rollout_ref.actor.clip_ratio_low=${clip_ratio_low} \
    actor_rollout_ref.actor.clip_ratio_high=${clip_ratio_high} \
    actor_rollout_ref.actor.clip_ratio_c=10.0 \
    actor_rollout_ref.actor.fsdp_config.param_offload=${offload} \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=${offload} \
    actor_rollout_ref.actor.use_dynamic_bsz=${use_dynamic_bsz} \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${ppo_max_token_len_per_gpu} \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=${use_dynamic_bsz} \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${ppo_max_token_len_per_gpu} \
    actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.8 \
    actor_rollout_ref.rollout.n=${n_resp_per_prompt} \
    actor_rollout_ref.rollout.temperature=${temperature} \
    actor_rollout_ref.rollout.top_p=${top_p} \
    actor_rollout_ref.rollout.top_k="${top_k}" \
    actor_rollout_ref.rollout.val_kwargs.temperature=${temperature} \
    actor_rollout_ref.rollout.val_kwargs.top_p=${top_p} \
    actor_rollout_ref.rollout.val_kwargs.top_k=${top_k} \
    algorithm.use_kl_in_reward=${use_kl_in_reward} \
    trainer.critic_warmup=0 \
    trainer.logger='["console","tensorboard"]' \
    trainer.project_name=${project_name} \
    trainer.experiment_name=${exp_name} \
    trainer.default_local_dir="${CKPTS_DIR}" \
    trainer.rollout_data_dir="${CKPTS_DIR}/train_sample_log/" \
    trainer.validation_data_dir="${CKPTS_DIR}/val_sample_log/" \
    trainer.n_gpus_per_node=8 \
    trainer.val_before_train=True \
    trainer.nnodes=${NNODES} \
    trainer.save_freq=-1 \
    trainer.test_freq=5 \
    trainer.total_epochs=10 $@
