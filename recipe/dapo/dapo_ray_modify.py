# ... (imports and class definition remain the same) ...
import ray
import os
import uuid
from collections import defaultdict
from copy import deepcopy
from pprint import pprint

import numpy as np
import torch
from tqdm import tqdm

from verl import DataProto
from verl.trainer.ppo.core_algos import agg_loss
from verl.trainer.ppo.metric_utils import (
    compute_data_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
    reduce_metrics,
)
from verl.trainer.ppo.ray_trainer import (
    AdvantageEstimator,
    RayPPOTrainer,
    apply_kl_penalty,
    compute_advantage,
    compute_response_mask,
)
from verl.utils.profiler import marked_timer
from verl.utils.rollout_skip import RolloutSkip


class RayDAPOTrainer(RayPPOTrainer):
    """
    Note that this trainer runs on the driver process on a single CPU/GPU node.
    """

    def _init_data_iter(self):
        """辅助函数：初始化或重置训练数据迭代器。"""
        self.train_iter = iter(self.train_dataloader)
        self.current_prompt_splits = []
        print("Data iterator reset/initialized.")

    def _get_next_prompt_chunk(self) -> DataProto:
        """
        辅助函数：获取下一个 prompt 数据块。
        如果当前队列为空，则从 dataloader 拉取一个新批次并拆分。
        """
        # 1. 检查队列是否为空
        if not self.current_prompt_splits:
            print("Prompt chunk queue empty, fetching new batch from dataloader...")
            try:
                # 2. 从迭代器拉取新数据
                batch_dict = next(self.train_iter)
            except StopIteration:
                # 3. 一个 epoch 结束，重置迭代器
                print("Epoch finished, resetting data iterator.")
                self._init_data_iter()
                batch_dict = next(self.train_iter)
            
            # 4. 处理原始数据
            gen_batch: DataProto = DataProto.from_single_dict(batch_dict)
            # if "multi_modal_data" in new_batch.non_tensor_batch.keys():
            #     gen_batch = new_batch.pop(
            #         batch_keys=["input_ids", "attention_mask", "position_ids"],
            #         non_tensor_batch_keys=["raw_prompt_ids", "multi_modal_data"],
            #     )
            # else:
            #     gen_batch = new_batch.pop(
            #         batch_keys=["input_ids", "attention_mask", "position_ids"],
            #         non_tensor_batch_keys=["raw_prompt_ids"],
            #     )
            
                        
            # gen_batch = gen_batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)
            
            num_gpus_total = self.config.trainer.n_gpus_per_node * self.config.trainer.nnodes
            tp_size = self.config.actor_rollout_ref.rollout.tensor_model_parallel_size
            wg_size = num_gpus_total // tp_size  # 这就是你的 dp_size
            N = len(gen_batch)
            split_size = (N + wg_size - 1) // wg_size  # = ceil(N / wg_size)
            split_size = max(1, split_size)
            
            # 7. 拆分并填充队列
            self.current_prompt_splits = gen_batch.split(split_size)
            for i, chunk in enumerate(self.current_prompt_splits):
                self.current_prompt_splits[i] = chunk.repeat(
                    repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True
                )
            print(f"Fetched new batch, split into {len(self.current_prompt_splits)} chunks of size ~{split_size}.")

        return self.current_prompt_splits.pop(0)

    def fit(self):
        """
        重构后的 PPO 训练循环，支持异步流式数据处理。
        """
        from omegaconf import OmegaConf
        from verl.utils.tracking import Tracking

        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        self.global_steps = 0
        self.gen_steps = 0  # gen_steps 将与 global_steps 同步增长

        # load checkpoint
        self._load_checkpoint()

        # validation before training
        if self.val_reward_fn is not None and self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            assert val_metrics, f"{val_metrics=}"
            pprint(f"Initial validation metrics: {val_metrics}")
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return

        if self.config.actor_rollout_ref.rollout.get("skip_rollout", False):
            rollout_skip = RolloutSkip(self.config, self.actor_rollout_wg)
            rollout_skip.wrap_generate_sequences()

        
        
        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="Training Progress")

        # we start from step 1
        self.global_steps += 1
        self.gen_steps += 1
        last_val_metrics = None

        # (Profiling setup... 你可以保留你之前的)
        prev_step_profile = False
        curr_step_profile = (
            self.global_steps in self.config.global_profiler.steps
            if self.config.global_profiler.steps is not None
            else False
        )
        next_step_profile = False


        # --- 初始化数据流 ---
        self._init_data_iter()

        # --- 初始化异步任务池 ---
        num_gpus_total = self.config.trainer.n_gpus_per_node * self.config.trainer.nnodes
        tp_size = self.config.actor_rollout_ref.rollout.tensor_model_parallel_size
        wg_size = num_gpus_total // tp_size  # DP group 数量
        
        def tp_group_ids(dp_rank: int, tp: int):
            return dp_rank * tp
        
        refs = []
        ref_to_slot = {}  # 存储 {future: {dp_rank, base_chunk}}

        # --- 预热/启动管线 ---
        print(f"Priming pipeline with {wg_size} TP groups...")
        for r in range(wg_size):
            try:
                prompt_chunk = self._get_next_prompt_chunk()
            except StopIteration:
                print("Warning: Not enough data to prime all workers. Starting with fewer.")
                break  # 如果数据加载器太小
            
            rank = tp_group_ids(r, tp_size)
            ref = self.actor_rollout_wg.generate_sequences_rl_lab(
                prompt_chunk, rank=rank, blocking_gen=False
            )
            refs.append(ref)
            ref_to_slot[ref] = {"dp_rank": r, "base": prompt_chunk}
        
        if not refs:
            print("Error: No data to process. Exiting.")
            return

        # --- 初始化用于“更新”的累积器 ---
        timing_raw = defaultdict(float)
        batch_to_update = None           # 用于累积已处理的数据块
        num_prompt_in_update_batch = 0 # 用于累积已过滤的 prompt 数量
        num_gen_batches_in_update = 0  # 用于累积处理了多少个生成批次

        # === 主训练循环 (取代 for epoch / for batch_dict) ===
        while self.global_steps <= self.total_training_steps:
            
            # --- 1. 等待任意一个任务完成 ---
            # 如果 refs 为空（所有worker都空闲了），我们必须在循环末尾处理
            if not refs:
                print("All workers idle, forcing update...")
            else:
                try:
                    ready, _ = ray.wait(refs, num_returns=1)
                except ray.exceptions.RayTaskError as e:
                    print(f"A Ray task failed: {e}")
                    # 在这里添加更健壮的错误处理，例如重试或退出
                    raise e
                ref = ready[0]

                # --- 2. 取回结果和元数据 ---
                refs.remove(ref)
                slot = ref_to_slot.pop(ref)
                dp_rank = slot["dp_rank"]
                prompt_chunk = slot["base"]  # 这是对应的 prompt 数据块
                
                with marked_timer("gen_wait", timing_raw):
                    gen_result_chunk = ray.get(ref) # 这是 generate_sequences 的 DataProto 结果
                
                timing_raw.update(gen_result_chunk.meta_info.get("timing", {}))
                gen_result_chunk.meta_info.pop("timing", None)
                
                num_gen_batches_in_update += 1 # 增加“生成批次”计数器

                # --- 3. 【核心修正】处理这个刚完成的 *数据块* ---
                # 我们从 prompt_chunk 开始，逐步合并数据
                
                processed_chunk = prompt_chunk  # processed_chunk 的 bsz = 1024

                # ======== REMAX 逻辑 (在分片上运行) ========
                if self.config.algorithm.adv_estimator == AdvantageEstimator.REMAX:
                    with marked_timer("gen_max", timing_raw, "red"):
                        gen_baseline_batch = deepcopy(processed_chunk)
                        gen_baseline_batch.meta_info["do_sample"] = False
                        # 注意：这里是阻塞调用，如果它很慢，也需要异步化
                        gen_baseline_output = self.actor_rollout_wg.generate_sequences(gen_baseline_batch)
                        
                        # 合并 baseline 结果 (bsz=1024)
                        processed_chunk = processed_chunk.union(gen_baseline_output)
                        reward_baseline_tensor = self.reward_fn(processed_chunk)
                        reward_baseline_tensor = reward_baseline_tensor.sum(dim=-1)
                        
                        processed_chunk.pop(batch_keys=list(gen_baseline_output.batch.keys()))
                        processed_chunk.batch["reward_baselines"] = reward_baseline_tensor
                        del gen_baseline_batch, gen_baseline_output

                # 为这个分片创建 UID
                processed_chunk.non_tensor_batch["uid"] = np.array(
                    [str(uuid.uuid4()) for _ in range(len(processed_chunk))], dtype=object
                )

                # 【修复】现在合并 actor 生成的结果 (bsz=1024 vs bsz=1024)
                processed_chunk = processed_chunk.union(gen_result_chunk)
                
                reward_extra_infos_dict_chunk = {} # 用于收集这个分片的元数据
                with marked_timer("reward", timing_raw, "yellow"):
                    # ======== Reward 计算 (在分片上运行) ========
                    if self.use_rm:
                        reward_tensor = self.rm_wg.compute_rm_score(processed_chunk)
                        processed_chunk = processed_chunk.union(reward_tensor)

                    try:
                        reward_result = self.reward_fn(processed_chunk, return_dict=True)
                        reward_tensor = reward_result["reward_tensor"]
                        reward_extra_infos_dict_chunk = reward_result.get("reward_extra_info", {})
                    except Exception as e:
                        print(f"Error in reward_fn: {e}")
                        reward_tensor = self.reward_fn(processed_chunk)
                        reward_extra_infos_dict_chunk = {}

                    processed_chunk.batch["token_level_scores"] = reward_tensor
                    
                    if reward_extra_infos_dict_chunk:
                        processed_chunk.non_tensor_batch.update(
                            {k: np.array(v) for k, v in reward_extra_infos_dict_chunk.items()}
                        )

                    if self.config.algorithm.use_kl_in_reward:
                        processed_chunk, kl_metrics = apply_kl_penalty(
                            processed_chunk, kl_ctrl=self.kl_ctrl_in_reward, kl_penalty=self.config.algorithm.kl_penalty
                        )
                        # TODO: 你需要累积 kl_metrics 以便稍后记录
                        # metrics.update(kl_metrics) # 'metrics' 此时还未定义
                    else:
                        processed_chunk.batch["token_level_rewards"] = processed_chunk.batch["token_level_scores"]

                # --- 4. 过滤与累积 ---
                num_prompts_in_chunk = 0
                if not self.config.algorithm.filter_groups.enable:
                    filtered_chunk = processed_chunk
                    # 计算这个 chunk 中有多少 *唯一* 的 prompt
                    num_prompts_in_chunk = len(np.unique(processed_chunk.non_tensor_batch["uid"])) // self.config.actor_rollout_ref.rollout.n
                else:
                    # ======== 过滤逻辑 (在分片上运行) ========
                    metric_name = self.config.algorithm.filter_groups.metric
                    if metric_name == "seq_final_reward":
                        processed_chunk.non_tensor_batch["seq_final_reward"] = (
                            processed_chunk.batch["token_level_rewards"].sum(dim=-1).numpy()
                        )
                    elif metric_name == "seq_reward":
                        processed_chunk.non_tensor_batch["seq_reward"] = (
                            processed_chunk.batch["token_level_scores"].sum(dim=-1).numpy()
                        )
                    
                    prompt_uid2metric_vals = defaultdict(list)
                    for uid, metric_val in zip(
                        processed_chunk.non_tensor_batch["uid"], processed_chunk.non_tensor_batch[metric_name], strict=True
                    ):
                        prompt_uid2metric_vals[uid].append(metric_val)

                    prompt_uid2metric_std = {}
                    for prompt_uid, metric_vals in prompt_uid2metric_vals.items():
                        prompt_uid2metric_std[prompt_uid] = np.std(metric_vals)

                    kept_prompt_uids = [
                        uid for uid, std in prompt_uid2metric_std.items()
                        if std > 0 or len(prompt_uid2metric_vals[uid]) == 1
                    ]
                    num_prompts_in_chunk = len(kept_prompt_uids) # 过滤后的 prompt 数量

                    kept_traj_idxs = []
                    for idx, traj_from_prompt_uid in enumerate(processed_chunk.non_tensor_batch["uid"]):
                        if traj_from_prompt_uid in kept_prompt_uids:
                            kept_traj_idxs.append(idx)
                    
                    if kept_traj_idxs:
                        filtered_chunk = processed_chunk[kept_traj_idxs]
                    else:
                        filtered_chunk = None # 这个分片可能被完全过滤掉了

                # 累积用于 PPO 更新的批次
                if filtered_chunk:
                    if batch_to_update is None:
                        batch_to_update = filtered_chunk
                    else:
                        batch_to_update = DataProto.concat([batch_to_update, filtered_chunk])
                
                num_prompt_in_update_batch += num_prompts_in_chunk

                # --- 5. 给这个空闲的 worker 派发新任务 ---
                # *在*执行可能很慢的PPO更新*之前*就派发新任务，保持 GPU 忙碌
                try:
                    next_prompt_chunk = self._get_next_prompt_chunk()
                    new_ref = self.actor_rollout_wg.generate_sequences_rl_lab(
                        next_prompt_chunk, rank=tp_group_ids(dp_rank, tp_size), blocking_gen=False
                    )
                    refs.append(new_ref)
                    ref_to_slot[new_ref] = {"dp_rank": dp_rank, "base": next_prompt_chunk}
                except StopIteration:
                    # 应该不会发生，因为 _get_next_prompt_chunk 会自动重置
                    print(f"Worker {dp_rank} becoming idle, data source unexpectedly empty.")
                except Exception as e:
                    print(f"Error getting next chunk or submitting task: {e}")
                    # 这个 worker 将保持空闲，直到下一个 ray.wait() 周期
            
            # --- 6. 检查是否执行 PPO 更新 ---
            prompt_bsz = self.config.data.train_batch_size
            is_batch_full = num_prompt_in_update_batch >= prompt_bsz
            is_last_step = self.global_steps >= self.total_training_steps
            max_num_gen_batches = self.config.algorithm.filter_groups.max_num_gen_batches
            is_gen_limit_reached = (max_num_gen_batches > 0) and (num_gen_batches_in_update >= max_num_gen_batches)
            
            # 触发更新的条件：
            # 1. 批次已满
            # 2. 这是最后一步
            # 3. 生成批次达到上限（用于过滤）
            # 4. (重要) 没有更多任务在运行，且累积器中还有数据
            if (is_batch_full or is_last_step or is_gen_limit_reached) or \
               (len(refs) == 0 and batch_to_update is not None):
                
                if is_gen_limit_reached and not (is_batch_full or is_last_step):
                    raise ValueError(
                        f"{num_gen_batches_in_update=} >= {max_num_gen_batches=}."
                        + " Generated too many. Please check if your data are too difficult."
                    )
                
                if batch_to_update is None or len(batch_to_update) == 0:
                    print("Skipping update step: No data collected after filtering.")
                    if len(refs) == 0:
                        print("No more work and no data. Exiting training loop.")
                        break # 退出 while 循环
                    continue # 回到 ray.wait()

                print(f"--- Performing PPO Update Step {self.global_steps} ---")
                print(f"Batch accumulated with {num_prompt_in_update_batch} prompts from {num_gen_batches_in_update} gen batches.")
                

                with marked_timer("start_profile", timing_raw):
                    self._start_profiling(
                        not prev_step_profile and curr_step_profile
                        if self.config.global_profiler.profile_continuous_steps
                        else curr_step_profile
                    )


                # 对齐批次大小
                traj_bsz = self.config.data.train_batch_size * self.config.actor_rollout_ref.rollout.n
                batch = batch_to_update[:traj_bsz]
                metrics = {} # 为这个 PPO step 初始化 metrics

                # === PPO 更新逻辑 (与你原来的一致) ===
                with marked_timer("step", timing_raw):
                    batch.batch["response_mask"] = compute_response_mask(batch)
                    if self.config.trainer.balance_batch:
                        self._balance_batch(batch, metrics=metrics)
                    batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()
                    
                    with marked_timer("old_log_prob", timing_raw, "blue"):
                        old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
                        # ... (熵和 metrics 的计算) ...
                        metrics.update(old_log_prob_metrics)
                        batch = batch.union(old_log_prob)

                    if self.use_reference_policy:
                        with marked_timer("ref", timing_raw, "olive"):
                            ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                            batch = batch.union(ref_log_prob)

                    if self.use_critic:
                        with marked_timer("values", timing_raw, "cyan"):
                            values = self.critic_wg.compute_values(batch)
                            batch = batch.union(values)

                    with marked_timer("adv", timing_raw, "brown"):
                        batch = compute_advantage(...) # (你的 adv 计算)
                    
                    if self.use_critic:
                        with marked_timer("update_critic", timing_raw, "pink"):
                            critic_output = self.critic_wg.update_critic(batch)
                            critic_output_metrics = reduce_metrics(critic_output.meta_info["metrics"])
                            metrics.update(critic_output_metrics)

                    if self.config.trainer.critic_warmup <= self.global_steps:
                        with marked_timer("update_actor", timing_raw, "red"):
                            actor_output = self.actor_rollout_wg.update_actor(batch)
                            actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                            metrics.update(actor_output_metrics)

                    rollout_data_dir = self.config.trainer.get("rollout_data_dir", None)
                    if rollout_data_dir:
                        # TODO: 你需要累积 reward_extra_infos_dict
                        self._log_rollout_data(batch, {}, timing_raw, rollout_data_dir)
                
                # === PPO 更新结束 ===

                with marked_timer("stop_profile", timing_raw):
                    # ... (你的停止分析逻辑) ...
                    pass

                # 收集和记录 metrics
                metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                n_gpus = self.resource_pool_manager.get_n_gpus()
                metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))
                
                metrics["train/num_gen_batches_in_update"] = num_gen_batches_in_update
                
                logger.log(data=metrics, step=self.global_steps)

                # 重置累积器
                batch_to_update = None
                num_prompt_in_update_batch = 0
                num_gen_batches_in_update = 0
                timing_raw = defaultdict(float)  # 清空 timing

                # 验证与保存
                if (
                    self.val_reward_fn is not None
                    and self.config.trainer.test_freq > 0
                    and (is_last_step or self.global_steps % self.config.trainer.test_freq == 0)
                ):
                    with marked_timer("testing", timing_raw, "green"):
                        val_metrics: dict = self._validate()
                        if is_last_step:
                            last_val_metrics = val_metrics
                        logger.log(data=val_metrics, step=self.global_steps)

                if self.config.trainer.save_freq > 0 and (
                    is_last_step or self.global_steps % self.config.trainer.save_freq == 0
                ):
                    with marked_timer("save_checkpoint", timing_raw, "green"):
                        self._save_checkpoint()

                # 检查是否退出
                if is_last_step:
                    pprint(f"Final validation metrics: {last_val_metrics}")
                    progress_bar.close()
                    # 确保所有工作进程都停止
                    for ref in refs:
                        ray.cancel(ref)
                    return # 退出 fit()

                # 推进
                progress_bar.update(1)
                self.global_steps += 1
                self.gen_steps += 1
            
            elif len(refs) == 0:
                # 如果没有触发更新（例如 batch_to_update 为 None），但工作队列已空
                print("All workers idle and no data buffered. Training finished.")
                break # 退出 while 循环

            # 如果批次未满，循环将继续，回到 ray.wait() 等待下一个分片完成

        # --- 循环结束后的清理 ---
        progress_bar.close()
        # 确保保存最后一步
        checkpoint_dir = os.path.join(self.config.trainer.default_local_dir, f"global_step_{self.global_steps}")
        if not os.path.exists(checkpoint_dir):
            timing_raw = defaultdict(float)
            with marked_timer("save_checkpoint", timing_raw, "green"):
                self._save_checkpoint()
            metrics = {f"timing/{k}": v for k, v in timing_raw.items()}
            logger.log(data=metrics, step=self.global_steps)

    # ... (你其他的类方法, 比如 _validate, _save_checkpoint 等保持不变) ...