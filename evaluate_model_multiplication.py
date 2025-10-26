import argparse
from contextlib import nullcontext
from dotmap import DotMap
from hydra import compose, initialize
import json
import matplotlib.pyplot as plt
import numpy as np
import omegaconf
from omegaconf import OmegaConf
import os
import torch
import torchinfo
from tqdm import tqdm, trange
from transformers import set_seed
from warnings import filterwarnings
filterwarnings("ignore")

from datetime import datetime
import logging
import multiprocessing as mp
from omegaconf import OmegaConf

import seaborn as sns

from src.tokenization import build_tokenizer
from src.data import build_loader, build_dataset
from src.model import build_model_from_scratch, DECODER_BASED
from src.evaluate import get_tokenwise_accuracy, get_instancewise_accuracy, get_answerwise_accuracy



def evaluate(args):    
    args = DotMap(args)
    config_path = args.config_path
    config_name = args.config_name
    overrides = args.overrides
    min_n_digits_1 = args.min_n_digits_1
    max_n_digits_1 = args.max_n_digits_1
    min_n_digits_2 = args.min_n_digits_2
    max_n_digits_2 = args.max_n_digits_2
    eval_step_digits_1 = args.step_digits_1
    eval_step_digits_2 = args.step_digits_2
    compile = args.compile

    # Hydra Compose
    initialize(version_base=None, job_name='eval', config_path=config_path) 
    cfg = compose(config_name=config_name, overrides=overrides)

    # Bring model configs
    logging_path = os.path.join("log", cfg.group_name, cfg.exp_name, f"seed{cfg.seed}_seedData{cfg.seed_data}")
    with open(os.path.join(logging_path, "cfg.json")) as f:
        dict_cfg = json.load(f)
    for k in dict_cfg['model']:
        cfg.model[k] = dict_cfg['model'][k]
    
    now = datetime.now().strftime('%Y_%m_%d_%H_%M_%S_%f')
    log_formatter = logging.Formatter('[%(asctime)s] [%(levelname)s/%(processName)s] %(message)s')
    file_handler = logging.FileHandler(os.path.join(logging_path, f'EVAL_{now}.log'))
    file_handler.setFormatter(log_formatter)
    log = mp.get_logger()
    log.addHandler(file_handler)
    log.setLevel(logging.DEBUG)
    log.info("-------------------------------------------")
    log.info("------------- Evaluation Start ------------")
    log.info("-------------------------------------------")
    log.info(f"Logging path: {logging_path}")
    log.info("Config:")
    log.info(OmegaConf.to_yaml(cfg))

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
    
    # Training Misc
    model_name = cfg.model.model_name
    # logging_path = f"log/{cfg.group_name}/{cfg.exp_name}/seed{cfg.seed}_seedData{cfg.seed_data}"
    # log.info(logging_path)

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
    
    # Model
    model = build_model_from_scratch(cfg, tokenizer, device)
    if compile:
        model = torch.compile(model)  # compile!

    # get pretrained model
    model_path = os.path.join(logging_path, f'last_{model_name}.pt')
    if cfg.get('best', False) or not os.path.exists(model_path):
        log.info(f"Testing Best Model: {logging_path}")
        mode = 'best'
        model_path = os.path.join(logging_path, f'best_{model_name}.pt')
    if model_path.startswith(logging_path+'/last'):
        log.info(f"Testing Last Model: {logging_path}")
        mode = 'last'
    if not os.path.exists(os.path.join(model_path)):
        log.info(f"No model exists... Returning...: {logging_path}")
        return
    # if os.path.exists(os.path.join(logging_path, f'performances_EVAL_{mode}.json')):
    #     log.info(f"Evaluation is already done.: {logging_path}")
    #     return
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    model_summary = torchinfo.summary(model, depth=6)
    log.info(model_summary)

    losses = []
    tokenwise_accuracies = []
    instancewise_accuracies = []
    answerwise_accuracies = []

    cfg.task.train.min_n_digits_1=1
    cfg.task.train.max_n_digits_1=1
    cfg.task.train.min_n_digits_2=2
    cfg.task.train.max_n_digits_2=2
    cfg.task.train.n_data=1
    # cfg.task.train.randomize=False
    cfg.task.val.min_n_digits_1=1
    cfg.task.val.max_n_digits_1=1
    cfg.task.val.min_n_digits_2=2
    cfg.task.val.max_n_digits_2=2
    cfg.task.val.n_data=1
    cfg.task.val_long_first.min_n_digits_1=1
    cfg.task.val_long_first.max_n_digits_1=1
    cfg.task.val_long_first.min_n_digits_2=2
    cfg.task.val_long_first.max_n_digits_2=2
    cfg.task.val_long_first.n_data=1
    cfg.task.val_long_second.min_n_digits_1=1
    cfg.task.val_long_second.max_n_digits_1=1
    cfg.task.val_long_second.min_n_digits_2=2
    cfg.task.val_long_second.max_n_digits_2=2
    cfg.task.val_long_second.n_data=1

    os.makedirs(os.path.join(logging_path, "outputs"), exist_ok=True)

    reverse_n_digit = True
    r = -1 if reverse_n_digit else 1

    for n_digits_1 in list(range(min_n_digits_1, max_n_digits_1+1, eval_step_digits_1))[::r]:
        losses_ = []
        tokenwise_accuracies_ = []
        instancewise_accuracies_ = []
        answerwise_accuracies_ = []
        for n_digits_2 in list(range(min_n_digits_2, max_n_digits_2+1, eval_step_digits_2))[::r]:
            # try:
            cfg.task.val_long.min_n_digits_1 = n_digits_1
            cfg.task.val_long.max_n_digits_1 = n_digits_1
            cfg.task.val_long.min_n_digits_2 = n_digits_2
            cfg.task.val_long.max_n_digits_2 = n_digits_2
            log.info(f"#digits_1={n_digits_1}")
            log.info(f"#digits_2={n_digits_2}")
            
            output_file_name = os.path.join(logging_path, 'outputs', f"x_{n_digits_1}_{n_digits_2}_")

            # Random seed
            set_seed(seed=999)

            # Dataset / Dataloader
            dataset = build_dataset(cfg, verbose=False)
            loader = build_loader(cfg, dataset, tokenizer, device)

            phase = 'val_long'
        
            # Training Epoch
            pbar = tqdm(loader[phase])
            loss_sum = 0.
            tokenwise_correct_sum = 0
            num_tokens_sum = 0
            instancewise_correct_sum = 0
            answerwise_correct_sum = 0
            for batch_idx, model_inputs in enumerate(pbar):
                model_inputs['loss_reduction'] = 'sum'
                with ctx:
                    model_output = model(**model_inputs)
                    loss = model_output.loss.float().item()
                with torch.no_grad():
                    batchsize = len(model_inputs['input_ids'])
                    loss_sum += loss
                    logits = model_output.logits
                    pred = torch.argmax(logits, dim=-1)
                    
                    pred_ = pred.cpu()
                    pred_[torch.cumsum(model_inputs['input_ids'].cpu()==eq_token_id, dim=1)==0] = id_0
                    pred_decoded = tokenizer.decode_batch(pred_[:, :-1].tolist())
                    label_decoded = tokenizer.decode_batch(model_inputs['input_ids'].cpu().tolist())
                    tokenwise_correct, num_tokens = get_tokenwise_accuracy(cfg, pred, model_inputs['labels'], pad_token_id, division=False)
                    instancewise_correct, _ = get_instancewise_accuracy(cfg, pred, model_inputs['labels'], pad_token_id, division=False)
                    answerwise_correct, _ = get_answerwise_accuracy(cfg, pred, model_inputs['labels'], eos_token_id=eos_token_id, sep_token_id=sep_token_id, division=False)
                    tokenwise_correct_sum += tokenwise_correct.item()
                    num_tokens_sum += num_tokens.item()
                    instancewise_correct_sum += instancewise_correct.item()
                    answerwise_correct_sum += answerwise_correct.item()
                    # if n_digits==4:
                    #     for _ in range(min(1, batchsize)):
                    #         with open(os.path.join(logging_path, f'Operand{n_operands}.txt'), 'a' if batch_idx else 'w') as f:
                    #             print("Input     :", model_inputs['input_ids'][_].cpu().numpy() - id_0, file=f)
                    #             if 'position_ids' in model_inputs:
                    #                 print("Position  :", model_inputs['position_ids'][:, _].cpu().numpy(), file=f)
                    #             if model_name in DECODER_BASED:
                    #                 lab = model_inputs['labels'][_, 1:]
                    #                 print("Prediction:", pred[_, :-1][lab != -100].cpu().numpy() - id_0, file=f)
                    #             else:
                    #                 lab = model_inputs['labels'][_]
                    #                 print("Prediction:", pred[_][lab != -100].cpu().numpy() - id_0, file=f)
                    #             print("Label     :", lab[lab != -100].cpu().numpy() - id_0, file=f)
                    pbar.set_description(f"Loss:{loss/num_tokens:.3g}"
                                            f" | TokenAcc:{tokenwise_correct/num_tokens:.3g}"
                                            f" | InstAcc:{instancewise_correct/batchsize:.3g}"
                                            f" | AnsAcc:{answerwise_correct/batchsize:.3g}") 
                    with open(output_file_name, 'w' if batch_idx==0 else 'a') as f:
                        for _i_, (p, l) in enumerate(zip(pred_decoded, label_decoded)):
                            # print("DECOD:", tokenizer.decode(pred[_i_].cpu().numpy()))
                            # print("LABEL:", tokenizer.decode(model_inputs["input_ids"][_i_].cpu().numpy()))
                            print("DECOD:", "$ "+p, file=f)
                            print("LABEL:", l, file=f)
                            print("", file=f)
            
            # Logging
            loss_avg = loss_sum/num_tokens_sum
            tokenwise_accuracy_avg = (tokenwise_correct_sum/num_tokens_sum)
            instancewise_accuracy_avg = instancewise_correct_sum/len(dataset[phase])
            answerwise_accuracy_avg = answerwise_correct_sum/len(dataset[phase])
            log.info(f"seed({cfg.seed},{cfg.seed_data}) #digits_1={n_digits_1} #digits_2={n_digits_2}"
                  f" Loss {loss_avg:.6f}"
                  f" TokenAcc {tokenwise_accuracy_avg:.6f}"
                  f" InstAcc {instancewise_accuracy_avg:.6f}"
                  f" AnsAcc {answerwise_accuracy_avg:.6f}\n")
            losses_.append(loss_avg)
            tokenwise_accuracies_.append(tokenwise_accuracy_avg)
            instancewise_accuracies_.append(instancewise_accuracy_avg)
            answerwise_accuracies_.append(answerwise_accuracy_avg)
            os.rename(output_file_name, output_file_name+f"EM{instancewise_accuracy_avg*100:.3f}.log")

            # except Exception as e:
            #     log.info(e)
            #     log.info(f"#digits={n_digits_1} #operands={n_digits_2} Loss {None} TokenAcc {None} InstAcc {None}")
            #     losses_.append(None)
            #     tokenwise_accuracies_.append(None)
            #     instancewise_accuracies_.append(None)

        losses.append(losses_[::-1])
        tokenwise_accuracies.append(tokenwise_accuracies_[::-1])
        instancewise_accuracies.append(instancewise_accuracies_[::-1])
        answerwise_accuracies.append(answerwise_accuracies_[::-1])

    # Save loggings
    n_digits_1_arr = list(range(min_n_digits_1, max_n_digits_1+1, eval_step_digits_1))
    n_digits_2_arr = list(range(min_n_digits_2, max_n_digits_2+1, eval_step_digits_2))
    log.info("X:")
    log.info(n_digits_1_arr)
    log.info("EM:")
    log.info(instancewise_accuracies[::r])
    perf_dict = {
        'n_digits_1': n_digits_1_arr,
        'n_digits_2': n_digits_2_arr,
        'losses': losses[::r],
        'tokenwise_accuracies': tokenwise_accuracies[::r],
        'instancewise_accuracies': instancewise_accuracies[::r],
        'answerwise_accuracies': answerwise_accuracies[::r]
    }
    with open(os.path.join(logging_path, f'performances_EVAL_{mode}.json'), 'w') as f:
        json.dump(perf_dict, f, indent=2)

    # Plot
    for acc_type in ['tokenwise_accuracies', 'instancewise_accuracies', 'answerwise_accuracies']:
        fig, ax = plt.subplots(figsize=(5,4))
        sns.heatmap(np.array(perf_dict[acc_type]) * 100., 
                    vmin=0., vmax=100.,
                    cmap='YlGnBu', # 'YlGnBu', 'icefire_r'
                    cbar=True,
                    xticklabels=n_digits_2_arr,
                    yticklabels=n_digits_1_arr,
                    ax=ax
                    )
        ax.set_xlabel('Length of Second Operand')
        ax.set_ylabel('Length of First Operand')
        bx = dict_cfg['task']['train']['max_n_digits_2']/eval_step_digits_2
        by = dict_cfg['task']['train']['max_n_digits_1']/eval_step_digits_1
        ax.hlines(0, 0, bx, 'r', linewidth=2)
        ax.hlines(by, 0, bx, 'r', linewidth=2)
        ax.vlines(0, 0, by, 'r', linewidth=2)
        ax.vlines(bx, 0, by, 'r', linewidth=2)
        ax.xaxis.tick_top()
        xticks = np.array([min_n_digits_2] + list(range(5, max_n_digits_2, 5)) + [max_n_digits_2])
        ax.set_xticks(xticks-min_n_digits_2+0.5, xticks)
        yticks = np.array([min_n_digits_1] + list(range(5, max_n_digits_1, 5)) + [max_n_digits_1])
        ax.set_yticks(yticks-min_n_digits_1+0.5, yticks)
        ax.tick_params(labeltop=True, labelbottom=False, labelleft=True, labelright=False, pad=0, labelsize=10)
        ax.set_title(f"{acc_type.replace('_', ' ').capitalize()} (%)")
        fig.tight_layout()
        plt.savefig(os.path.join(logging_path, f"eval_{acc_type}.pdf"))

    
if __name__ == '__main__':
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--config_path', type=str,  default='./configs')
    parser.add_argument('--config_name', type=str,  default='config')
    parser.add_argument('--min_n_digits_1',type=int,  default=1)
    parser.add_argument('--max_n_digits_1',type=int,  default=30)
    parser.add_argument('--min_n_digits_2',  type=int,  default=1)
    parser.add_argument('--max_n_digits_2',  type=int,  default=30)
    parser.add_argument('--step_digits_1',     type=int,  default=1)
    parser.add_argument('--step_digits_2',   type=int,  default=1)
    parser.add_argument('--compile',   action='store_true')
    parser.add_argument('--overrides',   type=str,  default=[],  nargs='*')
    args = parser.parse_args()

    evaluate(vars(args))