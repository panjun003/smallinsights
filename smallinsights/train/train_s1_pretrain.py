
import logging
import argparse
from datetime import datetime
from contextlib import nullcontext
from dataclasses import asdict
import os
import time
import wandb
from tqdm import tqdm
import torch

from smallinsights.comm.utils import autodetect_device_type, compute_init, DummyWandb, print0, get_bfloat16_peak_flops, compute_cleanup
from smallinsights.train.config import load_config, S1PretrainConfig
from smallinsights.tokenizer.tokenizer_py import get_tokenizer, get_token_bytes
from smallinsights.model.gpt import GPT
from smallinsights.data.datasets_loader import tokenizing_distributed_data_loader
from smallinsights.eval.evaluate_bpb import evaluate_bpb
from smallinsights.eval.base_eval import evaluate_model
from smallinsights.inference.engine import Engine
from smallinsights.model.checkpoint import save_checkpoint


logger = logging.getLogger()
logger.setLevel(logging.INFO)

def train(args):
    config:S1PretrainConfig = load_config(args.config)
    now = datetime.now()
    print(config)

    device_type = config.device
    device_type = autodetect_device_type() if device_type == "" else device_type
    ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
    master_process = ddp_rank == 0 # this process will do logging, checkpointing etc.
    autocast_ctx = torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16) if device_type == "cuda" else nullcontext()
    synchronize = torch.cuda.synchronize if device_type == "cuda" else lambda: None
    get_max_memory = torch.cuda.max_memory_allocated if device_type == "cuda" else lambda: 0

    tokenizer = get_tokenizer(config.tokenizer.path)
    token_bytes = get_token_bytes(config.tokenizer.path, device)
    vocab_size = tokenizer.get_vocab_size()
    print0(f"Vocab size: {vocab_size:,}")

    # tokens per iteration for a single rank
    tokens_per_fwdbwd = config.pretrain.device_batch_size * config.pretrain.max_seq_len
    # total tokens per iteration for all ranks
    world_tokens_per_fwdbwd = tokens_per_fwdbwd * ddp_world_size
    assert config.pretrain.total_batch_size_in_token % world_tokens_per_fwdbwd == 0
    grad_accum_steps = config.pretrain.total_batch_size_in_token // world_tokens_per_fwdbwd

    print0(f"Tokens / micro-batch / rank: {config.pretrain.device_batch_size} x {config.pretrain.max_seq_len} = {tokens_per_fwdbwd:,}")
    print0(f"Tokens / micro-batch: {world_tokens_per_fwdbwd:,}")
    print0(f"Total batch size {config.pretrain.total_batch_size_in_token:,} => gradient accumulation steps: {grad_accum_steps}")

    # no actual memory is allocated for their parameters — only shapes and dtypes are recorded.
    with torch.device("meta"):
        model = GPT(config.model)
    model.to_empty(device=device)
    model.init_weights()

    # original, uncompiled model, for saving raw model state_dict
    orig_model = model
    model = torch.compile(model, dynamic=False)
    num_params = sum(p.numel() for p in model.parameters())
    
    model_tags = [
        f"nl{config.model.num_layer}",
        f"ll{config.model.num_layer_loop}",
        f"md{config.model.embd_dim}",
        f"is{config.model.intermediate_size}",
        f"nh{config.model.num_head}",
        f"hd{config.model.head_dim}",
        f"kv{config.model.num_kv_head}",
        f"ne{config.model.num_experts}",
        f"bt{config.model.block_type}",
        f"tp{num_params}"
    ]
    if config.model.block_type == "BlockMultiLinear":
        model_tags.append(f"nl{config.model.num_linear_layer}")
    model_tag = "_".join(model_tags)
    run = f"{config.stage}_{config.data.name}_{model_tag}_{now.strftime('%Y-%m-%d-%H-%M-%S')}"
    use_dummy_wandb = run == "dummy" or not master_process
    wandb_run = DummyWandb() if use_dummy_wandb else wandb.init(project="smallinsights", name=run, config=asdict(config))
    checkpoint_root = os.path.join(config.pretrain.base_dir, config.tokenizer.name, model_tag, config.stage, config.data.name, "checkpoints")


    model.print_parameters()
    num_flops_per_token = model.estimate_flops()
    print0(f"Estimated FLOPs per token: {num_flops_per_token:e}")

    # Calculate number of iterations. Either it is given, or from target flops, or from target data:param ratio (in that order)
    target_flops = config.pretrain.target_flops
    target_param_data_ratio = config.pretrain.target_param_data_ratio
    num_iterations = config.pretrain.num_iterations
    assert num_iterations > 0 or target_param_data_ratio > 0 or target_flops > 0
    if num_iterations > 0:
        print0(f"Using user-provided number of iterations: {num_iterations:,}")
    elif target_flops > 0:
        # calculate the number of iterations from the target flops
        num_iterations = round(target_flops / (num_flops_per_token * config.pretrain.total_batch_size_in_token))
        print0(f"Calculated number of iterations from target FLOPs: {num_iterations:,}")
    elif target_param_data_ratio > 0:
        # calculate the number of iterations from the target param data ratio
        target_tokens = target_param_data_ratio * num_params
        num_iterations = target_tokens // config.pretrain.total_batch_size_in_token
        print0(f"Calculated number of iterations from target data:param ratio: {num_iterations:,}")
    else:
        raise ValueError("No training horizon specified")

    # -----------------------------------------------------------------------------
    # Initialize the Optimizer (Muon for Linear layers, AdamW for embedding and lm_head)
    optimizers = model.setup_optimizers(unembedding_lr=config.pretrain.unembedding_lr,
                                        embedding_lr=config.pretrain.embedding_lr,
                                        matrix_lr=config.pretrain.matrix_lr,
                                        weight_decay=config.pretrain.weight_decay)
    adamw_optimizer, muon_optimizer = optimizers


    # Initialize the DataLoaders for train/val
    train_loader = tokenizing_distributed_data_loader(
        dataset=config.data.name,
        tokenizer=tokenizer,
        data_dir=config.data.data_dir,
        B=config.pretrain.device_batch_size,
        T=config.pretrain.max_seq_len,
        split="train",
        device=device,
        datasets_config=config.data.training_datasets
    )
    # lazy load for val data loader
    build_val_loader = lambda: tokenizing_distributed_data_loader(
        dataset=config.data.validation_data_name,
        tokenizer=tokenizer,
        data_dir=config.data.validation_data_dir,
        B=config.pretrain.device_batch_size,
        T=config.pretrain.max_seq_len,
        split="val",
        device=device
    )

    # Momentum scheduler for Muon optimizer
    def get_muon_momentum(it:int):
        frac = min(it / 300, 1)
        momentum = (1 - frac) * 0.85 + frac * 0.95
        return momentum
    def get_lr_multiplier(it:int):
        warmup_iters = round(config.pretrain.warmup_ratio * num_iterations)
        warmdown_iters = round(config.pretrain.warmdown_ratio * num_iterations)
        if it < warmup_iters:
            return (it + 1) / warmup_iters
        elif it <= num_iterations - warmdown_iters:
            return 1.0
        else:
            progress = (num_iterations - it) / warmdown_iters
            return progress * 1.0 + (1 - progress) * config.pretrain.final_lr_frac
        
    # -----------------------------------------------------------------------------
    # Training loop
    min_val_bpb = float("inf")
    smooth_train_loss = 0 # EMA of training loss
    ema_beta = 0.9 # EMA decay factor
    total_training_time = 0 # total wall-clock time of training
    device_peak_flops = get_bfloat16_peak_flops() if device_type == 'cuda' else 100 * 1e12 
    # note that we run +1 steps only so that we can eval and save at the end
    for step in range(num_iterations + 1):
        last_step = step == num_iterations
        flops_so_far = num_flops_per_token * config.pretrain.total_batch_size_in_token * step

        # once in a while: evaluate the val bpb (all ranks participate)
        if last_step or step % config.pretrain.eval_every == 0:
            model.eval()
            val_loader = build_val_loader()
            eval_steps = config.pretrain.eval_tokens // (config.pretrain.device_batch_size * config.pretrain.max_seq_len * ddp_world_size)
            with autocast_ctx:
                val_bpb = evaluate_bpb(model, val_loader, eval_steps, token_bytes)
            print0(f"Step {step:05d} | Validation bpb: {val_bpb:.4f}")
            if val_bpb < min_val_bpb:
                min_val_bpb = val_bpb
            wandb_run.log({
                "step": step,
                "total_training_flops": flops_so_far,
                "total_training_time": total_training_time,
                "val/bpb": val_bpb,
            })
            model.train()

        # once in a while: estimate the CORE metric (all ranks participate)
        # use the original uncompiled model because the inputs keep changing shape
        results = {}
        if config.pretrain.core_metric_every > 0 and (last_step or (step > 0 and step % config.pretrain.core_metric_every == 0)):
            model.eval()
            with autocast_ctx:
                results = evaluate_model(config.pretrain.eval_bundle_dir, 
                                         orig_model,
                                         tokenizer,
                                         device,
                                         max_per_task=config.pretrain.core_metric_max_per_task)
            print0(f"Step {step:05d} | CORE metric: {results['core_metric']:.4f}")
            wandb_run.log({
                "step": step,
                "total_training_flops": flops_so_far,
                "core_metric": results["core_metric"],
                "centered_results": results["centered_results"],
            })
            model.train()


        # once in a while: sample from the model (only on master process)
        # use the original uncompiled model because the inputs keep changing shape
        if master_process and (last_step or (step > 0 and step % config.pretrain.sample_every == 0)):
            model.eval()
            prompts = [
                "The capital of France is",
                "The chemical symbol of gold is",
                "If yesterday was Friday, then tomorrow will be",
                "The opposite of hot is",
                "The planets of the solar system are:",
                "My favorite color is",
                "If 5*x + 3 = 13, then x is",
                "I have some small insights about the world, for example,"
            ]
            engine = Engine(orig_model, tokenizer) # use orig_model to avoid recompilation
            for prompt in prompts:
                tokens = tokenizer(prompt, prepend="<|bos|>")
                with autocast_ctx:
                    sample, _ = engine.generate_batch(tokens, num_samples=1, max_tokens=16, temperature=0)
                print0(tokenizer.decode(sample[0]))
            model.train()


        # save checkpoint at the end of the run (only on master process)
        if master_process and (last_step or (step > 0 and step % config.pretrain.save_every == 0)):
            checkpoint_dir = os.path.join(checkpoint_root, f"step_{step}")
            save_checkpoint(
                checkpoint_dir,
                step,
                orig_model.state_dict(),
                [opt.state_dict() for opt in optimizers], # TODO: make sure saving across ranks is done correctly
                {
                    "step": step,
                    "val_bpb": val_bpb, # loss at last step
                    "model_config": asdict(config.model),
                    "user_config": asdict(config), # inputs to the training script
                    "device_batch_size": config.pretrain.device_batch_size,
                    "max_seq_len": config.pretrain.max_seq_len,
                }
            )

        if last_step:
            break

        # -------------------------------------------------------------------------
        # single training step
        # evaluate the gradient
        synchronize()
        t0 = time.time()
        num_total_layers = config.model.num_layer * config.model.num_linear_layer
        x, y = next(train_loader) # kick off load of the very first batch of data
        expert_statistics = torch.zeros((num_total_layers, config.model.num_experts), device=device, requires_grad=False) if config.model.num_experts > 0 else None
        for micro_step in tqdm(range(grad_accum_steps), disable=True):
            with autocast_ctx:
                loss = model(x, y, expert_statistics=expert_statistics)
            train_loss = loss.detach()
            loss = loss / grad_accum_steps
            loss.backward()
            # prefetch the next batch while the GPU is busy with forward/backward
            x, y = next(train_loader)
            # expert_usage = expert_statistics / expert_statistics.sum(dim=-1, keepdim=True)
            # expert_usage.round_(decimals=3)
            # for i in range(num_total_layers):
            #     print(f"layer {i} experts statistics:")
            #     print(expert_statistics[i].tolist())
            #     print(expert_usage[i])

        
        # gridient clipping
        total_grad_norm = torch.nn.utils.get_total_norm(orig_model.parameters())
        if config.pretrain.grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(orig_model.parameters(), config.pretrain.grad_clip)
        lrm = get_lr_multiplier(step)
        for opt in optimizers:
            for group in opt.param_groups:
                group["lr"] = group["initial_lr"] * lrm
        muon_momentum = get_muon_momentum(step)
        for group in muon_optimizer.param_groups:
            group["momentum"] = muon_momentum
        for opt in optimizers:
            opt.step()
        model.zero_grad(set_to_none=True)
        synchronize()
        t1 = time.time()
        dt = t1 - t0

        # -------------------------------------------------------------------------

        # logging
        smooth_train_loss = ema_beta * smooth_train_loss + (1 - ema_beta) * train_loss.item() # EMA the training loss
        debiased_smooth_loss = smooth_train_loss / (1 - ema_beta**(step + 1)) # debias the EMA
        pct_done = 100 * step / num_iterations
        tok_per_sec = int(world_tokens_per_fwdbwd / dt)
        flops_per_sec = num_flops_per_token * config.pretrain.total_batch_size_in_token / dt
        peak_flops = device_peak_flops * ddp_world_size 
        mfu = 100 * flops_per_sec / peak_flops # in %
        if step > 10:
            total_training_time += dt # only count the time after the first 10 steps
        print0(f"step {step:05d}/{num_iterations:05d} ({pct_done:.2f}%) | loss: {debiased_smooth_loss:.6f} | lrm: {lrm:.2f} | dt: {dt * 1000:.2f}ms | tok/sec: {tok_per_sec:,} | mfu: {mfu:.2f} | total time: {total_training_time/60:.2f}m")
        if step % 10 == 0:
            wandb_run.log({
                "step": step,
                "total_training_flops": flops_so_far,
                "total_training_time": total_training_time,
                "train/loss": debiased_smooth_loss,
                "train/lrm": lrm,
                "train/dt": dt,
                "train/tok_per_sec": tok_per_sec,
                "train/mfu": mfu,
                "train/grad_norm": total_grad_norm,
            })
        if config.model.num_experts > 0:
            expert_usage = expert_statistics / expert_statistics.sum(dim=-1, keepdim=True)
            expert_usage.round_(decimals=3)
            expert_usage_log = {}
            expert_usage_print = []
            # too many experts in total, we skip values by step.
            for i in range(0, num_total_layers, num_total_layers // 4):
                for j in range(0, config.model.num_experts, config.model.num_experts // 4):
                    expert_usage_log["moe/layer_{i}_expert_{j}_usage"] = expert_usage[i][j].item()
                    expert_usage_print.append(f"{i},{j}:{expert_usage[i][j].item():.3f}")
            if step % 10 == 0:
                wandb.log(expert_usage_log, step=step)
            print0(f"expert {'|'.join(expert_usage_print)}")
            
    wandb_run.finish() # wandb run finish
    compute_cleanup()
            
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Pretraining Stage')
    parser.add_argument('--config', type=str, default='', help='pretraining config file')
    args = parser.parse_args()
    train(args)