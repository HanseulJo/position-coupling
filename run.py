"""PyTorch-based Runner"""

import argparse
from contextlib import nullcontext
from dotmap import DotMap
from hydra import compose, initialize
import json
import math
import matplotlib.pyplot as plt
import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':16:8'
os.environ['CUDA_LAUNCH_BLOCKING']='1'
os.environ['MKL_THREADING_LAYER'] = 'GNU'
import torch
import torchinfo
from tqdm import tqdm
import transformers
from transformers import get_scheduler
import wandb
from warnings import filterwarnings
filterwarnings("ignore")
transformers.logging.set_verbosity_debug()
torch.autograd.set_detect_anomaly(True)

from datetime import datetime
import logging
import multiprocessing as mp
from omegaconf import OmegaConf

import sys
import time
import numpy as np
np.set_printoptions(threshold=sys.maxsize)

from src.tokenization import build_tokenizer
from src.data import build_dataset, build_loader
from src.model import build_model_from_scratch, DECODER_BASED
from src.training import get_custom_cosine_schedule_with_warmup, get_custom_linear_schedule_with_warmup, set_seed, group_parameters
from src.evaluate import get_tokenwise_accuracy, get_instancewise_accuracy, get_answerwise_accuracy
from src.common import print_example, print_2D

def run(args):
    args = DotMap(args)
    config_path = args.config_path
    config_name = args.config_name
    overrides = args.overrides

    # Hydra Compose
    initialize(version_base=None, job_name='train', config_path=config_path) 
    cfg = compose(config_name=config_name, overrides=overrides)

    logging_path = os.path.join("log", cfg.group_name, cfg.exp_name, f"seed{cfg.seed}_seedData{cfg.seed_data}")
    if not os.path.exists(logging_path):
        os.makedirs(logging_path)
    
    now = datetime.now().strftime('%Y_%m_%d_%H_%M_%S_%f')
    log_formatter = logging.Formatter('[%(asctime)s] [%(levelname)s/%(processName)s] %(message)s')
    file_handler = logging.FileHandler(os.path.join(logging_path, f'TRAIN_{now}.log'))
    file_handler.setFormatter(log_formatter)
    log = mp.get_logger()
    log.addHandler(file_handler)
    log.setLevel(logging.DEBUG)
    log.info("-------------------------------------------")
    log.info("-------------- Training Start -------------")
    log.info("-------------------------------------------")
    log.info(f"Logging path: {logging_path}")
    log.info("Config:")
    log.info(OmegaConf.to_yaml(cfg))
    
    # WandB
    dict_cfg = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    use_wandb = cfg.use_wandb
    if use_wandb:
        run = wandb.init(
            project=cfg.project_name, 
            entity=cfg.entity,
            config=dict_cfg,
            group=cfg.exp_name,
            reinit=True,
            settings=wandb.Settings(start_method="thread")
        ) 
    else:
        with open(os.path.join(logging_path, 'cfg.json'), 'w') as f:
            json.dump(dict_cfg, f, indent=2)

    # device
    if cfg.device=='cpu':
        device = torch.device('cpu')
        device_type = 'cpu'
    elif str(cfg.device).startswith('cuda:'):
        # device = torch.device(cfg.device)
        os.environ["CUDA_VISIBLE_DEVICES"]= cfg.device.split(":")[-1]
        device = torch.device('cuda')
        device_type = 'cuda'
    else:
        device = torch.device('cuda')
        device_type = 'cuda'

    # Data type & device
    dtype = cfg.dtype
    if dtype == 'bfloat16' and not torch.cuda.is_bf16_supported():
        dtype = 'float16' #if not torch.cuda.is_bf16_supported() else 'bfloat16'
    ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]
    if device_type == 'cuda':
        ctx = torch.amp.autocast('cuda',dtype=ptdtype)
        scaler = torch.amp.GradScaler('cuda',enabled=(dtype == 'float16'))
    else:
        ctx = nullcontext()
        scaler = None
    
    # Tokenizer
    if "IndexHints" in cfg.task.train.dataset_cls:
        cfg.task.vocab = " ".join(list(map(str, range(int(cfg.task.max_position)+10))) + \
                                  [cfg.task.symbol, '='])
    tokenizer = build_tokenizer(cfg)
    if "IndexHints" in cfg.task.train.dataset_cls:
        id_index_hint_begin = tokenizer.token_to_id('10')
        id_index_hint_end = tokenizer.token_to_id(str(int(cfg.task.max_position)+9))
    id_0 = tokenizer.token_to_id('0')
    pad_token_id = tokenizer.pad_token_id
    eos_token_id = tokenizer.eos_token_id
    eq_token_id = tokenizer.token_to_id('=')
    sep_token_id = tokenizer.token_to_id('>') if ('>' in tokenizer.get_vocab()) else eq_token_id

    # Random seed for data
    set_seed(seed=cfg.seed_data, device_type=device_type)

    # Dataset / Dataloader
    start_time = time.time()
    grad_accumulation_steps = cfg.training.gradient_accumulation_steps
    dataset = build_dataset(cfg)
    loader = build_loader(cfg, dataset, tokenizer, device)
    dict_cfg['time_data_generation(s)'] = time.time() - start_time

    # Random seed for model & training
    set_seed(seed=cfg.seed, device_type=device_type)

    # Model
    model = build_model_from_scratch(cfg, tokenizer, device)
    if getattr(cfg.model, 'compile', True):
        log.info("Getting a compiled model...")
        model = torch.compile(model)  # compile!
    model_summary = torchinfo.summary(model, depth=7)
    log.info(model_summary)
    dict_cfg['total_params'] = model_summary.total_params
    dict_cfg['trainable_params'] = model_summary.trainable_params

    # Optimizer
    optimizer_kwargs =  DotMap(OmegaConf.to_container(cfg.training.optimizer))
    optimizer_type = optimizer_kwargs.pop('type')
    model_parameters = group_parameters(model, cfg.training, cfg.training.optimizer.weight_decay)  # in order to ignore some parameters for weight decaying
    optimizer = getattr(torch.optim, optimizer_type)(model_parameters, **optimizer_kwargs)

    # LR scheduler
    n_steps = cfg.training.n_steps
    n_epochs = math.ceil(n_steps * grad_accumulation_steps / len(loader['train']))
    scheduler_kwargs = DotMap(OmegaConf.to_container(cfg.training.scheduler))
    warmup_ratio = scheduler_kwargs.pop('warmup_ratio')
    num_warmup_steps = int(warmup_ratio*n_steps) if warmup_ratio is not None else None
    decay_ratio = scheduler_kwargs.pop('decay_ratio', None)
    if decay_ratio is not None:
        scheduler_kwargs.num_decay_steps = int(decay_ratio*n_steps)
        scheduler_kwargs.num_stable_steps = n_steps - num_warmup_steps - scheduler_kwargs.num_decay_steps

    try:
        scheduler_type = scheduler_kwargs.pop('type')
        scheduler = get_scheduler(
            scheduler_type,
            optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=n_steps,
            scheduler_specific_kwargs=scheduler_kwargs,
        )
    except ValueError:
        if scheduler_kwargs.type == 'custom_cosine':
            scheduler = get_custom_cosine_schedule_with_warmup(
                optimizer,
                num_warmup_steps=num_warmup_steps,
                num_training_steps=n_steps,
                min_lr_ratio=scheduler_kwargs.min_lr_ratio
            )
        elif scheduler_kwargs.type == 'custom_linear':
            scheduler = get_custom_linear_schedule_with_warmup(
                optimizer,
                num_warmup_steps=num_warmup_steps,
                num_training_steps=n_steps,
                min_lr_ratio=scheduler_kwargs.min_lr_ratio
            )
        else:
            raise ValueError(f"Undefined scheduler_kwargs.type='{scheduler_kwargs.type}'")

    # Training Misc
    model_name = cfg.model.model_name
    calc_acc_every_epochs = cfg.training.calc_acc_every_epochs
    min_val_loss = 1e10
    grad_clip = cfg.training.grad_clip
    save = cfg.model.get('save', True)

    phases = list(loader.keys())  # ['train', 'val', 'val_long']
    phases.remove('val_long')
    phases.append('val_long')
    
    losses = {phase: [] for phase in phases}
    tokenwise_accuracies = {phase: [] for phase in phases}
    instancewise_accuracies = {phase: [] for phase in phases}
    answerwise_accuracies = {phase: [] for phase in phases}
    learning_rates = []

    ## Train! ##
    start_time = time.time()
    counter_training = 0
    for epoch in range(1, n_epochs+1):
        if counter_training >= n_steps * grad_accumulation_steps: break
        for phase in phases:
            model.train(phase == 'train')
            if phase != 'train' and not (epoch%calc_acc_every_epochs == 0 or epoch == n_epochs): continue
            # Training Epoch
            pbar = tqdm(loader[phase])
            loss_sum = 0.
            if epoch % calc_acc_every_epochs == 0 or epoch == 1:
                tokenwise_correct_sum = 0
                num_tokens_sum = 0
                instancewise_correct_sum = 0
                answerwise_correct_sum = 0
            for batch_idx, model_inputs in enumerate(pbar):
                model_inputs['loss_reduction'] = 'mean' if phase != 'train' else None
                model_inputs['output_attentions'] = False
                model_inputs['output_hidden_states'] = False
                if "IndexHints" in cfg.task.train.dataset_cls and cfg.task.get('hide_index_hints', False):
                    model_inputs['labels'] = torch.where(
                        torch.logical_and(model_inputs['labels'] >= id_index_hint_begin, 
                                          model_inputs['labels'] <= id_index_hint_end),
                        -100,
                        model_inputs['labels']
                    )
                with torch.set_grad_enabled(phase == 'train'):
                    with ctx:
                        model_output = model(**model_inputs)
                        loss = model_output.loss / grad_accumulation_steps
                    if phase == 'train' and epoch > 0:
                        counter_training += 1
                        if scaler is not None:
                            scaler.scale(loss).backward()
                            if grad_clip > 0.:
                                if counter_training % grad_accumulation_steps == 0:
                                    scaler.unscale_(optimizer)
                                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                        else:
                            loss.backward()
                            if grad_clip > 0.:
                                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                        if counter_training % grad_accumulation_steps == 0:
                            if scaler is not None:
                                scaler.step(optimizer)
                                scaler.update()
                            else:
                                optimizer.step()
                            optimizer.zero_grad(set_to_none=True)
                            scheduler.step()
                        
                with torch.no_grad():
                    batchsize = len(model_inputs['input_ids'])
                    loss *= grad_accumulation_steps
                    if batch_idx == 0:
                        logits = model_output.logits
                        pred = torch.argmax(logits, dim=-1)
                        d_positions = getattr(cfg.model, 'd_positions', None)
                        log.info(phase.upper())
                        if d_positions is None:
                            inp = model_inputs['input_ids'][0]
                            log.info(f"Input     : {(inp[inp!=pad_token_id].cpu().numpy() - id_0).tolist()}")
                            if 'position_ids' in model_inputs:
                                pos = model_inputs['position_ids'][0]
                                log.info(f"Position  : {(pos[inp!=pad_token_id].cpu().numpy()).tolist()}", )
                            if model_name in DECODER_BASED:
                                lab = model_inputs['labels'][0, 1:]
                                log.info(f"Prediction: {(pred[0, :-1][lab != -100].cpu().numpy() - id_0).tolist()}")
                            else:
                                lab = model_inputs['labels'][0]
                                log.info(f"Prediction: {(pred[0][lab != -100].cpu().numpy() - id_0).tolist()}")
                            log.info(f"Label     : {(lab[lab != -100].cpu().numpy() - id_0).tolist()}")  # [lab != -100]
                        elif not cfg.task.train.dataset_cls.startswith("MineSweeper"):
                            inp = model_inputs['input_ids'][0]
                            log.info(f"Input     : {inp[inp!=pad_token_id].cpu().numpy() - id_0}")
                            if 'position_ids' in model_inputs:
                                pos = model_inputs['position_ids'][:, 0]
                                log.info(f"Position  : {pos[:, inp!=pad_token_id].cpu().numpy()}")
                            if model_name in DECODER_BASED:
                                lab = model_inputs['labels'][0, 1:]
                                log.info(f"Prediction: {pred[0, :-1][lab != -100].cpu().numpy() - id_0}")
                            else:
                                lab = model_inputs['labels'][0]
                                log.info(f"Prediction: {pred[0][lab != -100].cpu().numpy() - id_0}")
                            log.info(f"Label     : {lab[lab != -100].cpu().numpy() - id_0}")
                        else: # e.g. Minesweeper with coupling
                            assert model_name in DECODER_BASED
                            print_2D(model_inputs, pred, id_0)
                    if epoch % calc_acc_every_epochs == 0 or epoch == n_epochs:
                        logits = model_output.logits
                        labels = model_inputs['labels']
                        pred = torch.argmax(logits, dim=-1)
                        tokenwise_correct, num_tokens = get_tokenwise_accuracy(cfg, pred, labels, tokenizer.pad_token_id, division=False)
                        instancewise_correct, _ = get_instancewise_accuracy(cfg, pred, labels, tokenizer.pad_token_id, division=False)
                        answerwise_correct, _ = get_answerwise_accuracy(cfg, pred, labels, eos_token_id=eos_token_id, sep_token_id=sep_token_id, division=False)
                        loss_sum += loss.float() * num_tokens
                        tokenwise_correct_sum += tokenwise_correct
                        num_tokens_sum += num_tokens
                        instancewise_correct_sum += instancewise_correct
                        answerwise_correct_sum += answerwise_correct.item()
                        pbar.set_description(f"({counter_training}/{n_steps*grad_accumulation_steps}) {phase.upper()} | "
                                             f"LR:{scheduler.get_last_lr()[0]:.4g} | "
                                             f"Loss:{loss:.4g} | "
                                             f"TokenAcc:{tokenwise_correct/num_tokens:.4f} | "
                                             f"InstAcc:{instancewise_correct/batchsize:.4f} | "
                                             f"AnsAcc:{answerwise_correct/batchsize:.4f}") 
                    else:
                        pbar.set_description(f"({counter_training}/{n_steps*grad_accumulation_steps}) {phase.upper()} | "
                                             f"LR:{scheduler.get_last_lr()[0]:.4g} | Loss:{loss:.4f}")        
            # Logging at the end of epoch
            loss_avg = (loss_sum/num_tokens_sum).item()
            losses[phase].append(loss_avg)
            if epoch % calc_acc_every_epochs == 0:
                tokenwise_accuracy_avg = (tokenwise_correct_sum/num_tokens_sum).item()
                instancewise_accuracy_avg = instancewise_correct_sum.item()/len(dataset[phase])
                answerwise_accuracy_avg = answerwise_correct_sum/len(dataset[phase])
                tokenwise_accuracies[phase].append(tokenwise_accuracy_avg)
                instancewise_accuracies[phase].append(instancewise_accuracy_avg)
                answerwise_accuracies[phase].append(answerwise_accuracy_avg)
                if phase == 'train':
                    learning_rates.append(scheduler.get_last_lr()[0])
            # W&B
            if use_wandb:
                log_data = {'loss': loss_avg}
                if epoch % calc_acc_every_epochs == 0:
                    log_data['tokenwise_accuracy'] = tokenwise_accuracy_avg
                    log_data['instancewise_accuracy'] = instancewise_accuracy_avg
                    log_data['answerwise_accuracy'] = answerwise_accuracy_avg
                log_data = {f"{phase}/{k}": v for k, v in log_data.items()}
                if phase == 'train':
                    log_data['misc/learning_rate'] = scheduler.get_last_lr()[0]
                run.log(log_data, step=counter_training)
            # Print result of epoch
            if epoch % calc_acc_every_epochs == 0:
                log.info(f"Epoch {epoch}/{n_epochs} {phase.upper()} "
                      f"Loss {loss_avg:.6f} "
                      f"TokenAcc {tokenwise_accuracy_avg:.6f} "
                      f"InstAcc {instancewise_accuracy_avg:.6f} "
                      f"AnsAcc {answerwise_accuracy_avg:.6f}")
            else:
                log.info(f"Epoch {epoch}/{n_epochs} {phase.upper()} Loss {loss_avg:.6f} ")
            # Plot results
            if phase == phases[-1] and epoch % calc_acc_every_epochs == 0:
                fig, ax = plt.subplots(1,1) 
                ax.plot(torch.arange(1,len(learning_rates)+1).numpy()*calc_acc_every_epochs, 
                        learning_rates, 
                        label=f" (Final:{learning_rates[-1]:.4g} | Max:{max(learning_rates):.4g})", 
                        marker='.')
                ax.legend()
                ax.set_title("Learning Rate")
                fig.savefig(os.path.join(logging_path, f"learning_rate.pdf"))
                plt.close(fig)
                fig, ax = plt.subplots(1,1) 
                for p in phases:
                    ax.semilogy(torch.arange(1,len(losses[p])+1).numpy()*calc_acc_every_epochs, 
                            losses[p], 
                            label=p+f" (Final:{losses[p][-1]:.3g} | Min:{min(losses[p]):.3g})", 
                            marker='.')
                ax.legend()
                ax.set_title("Loss")
                fig.savefig(os.path.join(logging_path, f"loss.pdf"))
                plt.close(fig)
                fig, ax = plt.subplots(1,1)
                for p in phases:
                    ax.plot(torch.arange(1,len(tokenwise_accuracies[p])+1).numpy()*calc_acc_every_epochs, 
                            tokenwise_accuracies[p], 
                            label=p+f" (Final:{tokenwise_accuracies[p][-1]:.3g} | Max:{max(tokenwise_accuracies[p]):.3g})", 
                            marker='.')
                ax.legend()
                ax.set_title("Tokenwise Accuracy")
                fig.savefig(os.path.join(logging_path, f"tokenwise_accuracy.pdf"))
                plt.close(fig)
                fig, ax = plt.subplots(1,1)
                for p in phases:
                    ax.plot(torch.arange(1,len(instancewise_accuracies[p])+1).numpy()*calc_acc_every_epochs,
                            instancewise_accuracies[p],
                            label=p+f" (Final:{instancewise_accuracies[p][-1]:.3g} | Max:{max(instancewise_accuracies[p]):.3g})",
                            marker='.')
                ax.legend()
                ax.set_title("Instance-wise Accuracy")
                fig.savefig(os.path.join(logging_path, f"instancewise_accuracy.pdf"))
                plt.close(fig)
                fig, ax = plt.subplots(1,1)
                for p in phases:
                    ax.plot(torch.arange(1,len(answerwise_accuracies[p])+1).numpy()*calc_acc_every_epochs,
                            answerwise_accuracies[p],
                            label=p+f" (Final:{answerwise_accuracies[p][-1]:.3g} | Max:{max(answerwise_accuracies[p]):.3g})",
                            marker='.')
                ax.legend()
                ax.set_title("Answer-wise Accuracy")
                fig.savefig(os.path.join(logging_path, f"answerwise_accuracy.pdf"))
                plt.close(fig)
            # Save Best Model (in terms of min val_long loss)
            if save and phase == 'val_long' and min_val_loss > losses['val_long'][-1]:
                min_val_loss = losses['val_long'][-1]
                torch.save(model.state_dict(), os.path.join(logging_path, f"best_{model_name}.pt"))
        
        log.info("")
    
    dict_cfg['time_training(s)'] = time.time() - start_time

    # Finish W&B
    if use_wandb:
        wandb.finish()
    
    # Save config
    dict_cfg['best_val_long_loss'] = min_val_loss
    dict_cfg['loss'] = losses
    dict_cfg['tokenwise_accuracy'] = tokenwise_accuracies
    dict_cfg['instancewise_accuracy'] = instancewise_accuracies
    try:
        for phase in phases:
            log.info(f"{phase.upper()} example generation...")
            _, _, _, example_text = print_example(cfg, ctx, epoch, phase, tokenizer, dataset, model, verbose=True)
            dict_cfg[f'example_{phase.upper()}dataset'] = example_text
            log.info("")
    except Exception:
        pass
    with open(os.path.join(logging_path, 'cfg.json'), 'w') as f:
        json.dump(dict_cfg, f, indent=2)

    # Save last model
    if save:
        torch.save(model.state_dict(), os.path.join(logging_path, f"last_{model_name}.pt"))


    log.info("Finished Training\n"
             f"LAST loss: {losses['train'][-1]:.6f} (train), {losses['val'][-1]:.6f} (val), {losses['val_long'][-1]:.6f} (val_long)\n"
             f"LAST TokAcc: {tokenwise_accuracies['train'][-1]:.6f} (train), {tokenwise_accuracies['val'][-1]:.6f} (val), {tokenwise_accuracies['val_long'][-1]:.6f} (val_long)\n"
             f"LAST EMAcc: {instancewise_accuracies['train'][-1]:.6f} (train), {instancewise_accuracies['val'][-1]:.6f} (val), {instancewise_accuracies['val_long'][-1]:.6f} (val_long)\n")
    
    
    


if __name__ == '__main__':
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--config_path', type=str,    default='./configs')
    parser.add_argument('--config_name', type=str,    default='config') 
    parser.add_argument('--overrides',   type=str,  default=[],  nargs='*')
    args = parser.parse_args()

    run(vars(args))