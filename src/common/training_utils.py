import time
import torch

from src.model import DECODER_BASED, ENCODER_DECODER_BASED, CustomDecoderOnlyT5
from copy import deepcopy

def print_training_update(phase,
                          device,
                          epoch,
                          step,
                          lr,
                          loss,
                          start_time):
    update_data = [
        phase.upper(), f'Device={device}', 
        f'Epoch={epoch}' if epoch is not None else None,
        f'Step={step}' if step is not None else None,
        f'LR={lr:.7f}' if lr is not None else None,
        f'Loss={loss:.5f}' if loss is not None else None,
        f'PassedTime={time.time() - start_time:.3f}s' if start_time is not None else None
    ]
    print('|', ' '.join(item for item in update_data if item), flush=True)

@torch.no_grad()
def print_example(cfg, ctx, epoch, phase, tokenizer, dataset, model:CustomDecoderOnlyT5, verbose=True):
    device = model.device
    data = dataset[phase][0]
    input_str, label_str = data[:2]
    input_positions, label_positions = None, None
    if len(data) > 2:
        input_positions, label_positions = data[2:]
    label_str = label_str.replace(" ", '')

    if cfg.model.model_name in DECODER_BASED and cfg.task.eos:
        input_ids = torch.LongTensor([enc.ids[:-1] for enc in tokenizer.encode_batch([f"{input_str}="])]).to(device)  # delete [EOS]
    elif cfg.model.model_name in ENCODER_DECODER_BASED+DECODER_BASED:
        input_ids = torch.LongTensor([enc.ids for enc in tokenizer.encode_batch([input_str])]).to(device)
    else:
        raise ValueError(f"model_name: {cfg.model.model_name}")
    
    max_length = len(input_str) + len(label_str) + 10
    position_ids = None
    if input_positions is not None:
        if cfg.model.d_positions is None:
            position_ids = [0] + input_positions + label_positions
            position_ids += [0] * (max_length - len(position_ids))
            position_ids = torch.LongTensor(position_ids)[None, :].to(device)
        else:
            input_positions = torch.tensor(input_positions).long()
            label_positions = torch.tensor(label_positions).long()
            position_ids = torch.cat([
                torch.zeros((cfg.model.d_positions, 1), dtype=torch.long),
                input_positions, label_positions,
            ], dim=1)
            position_ids = torch.cat([
                position_ids,
                torch.zeros((cfg.model.d_positions, max_length - position_ids.shape[1]), dtype=torch.long),
            ], dim=1)[:, None, :].to(device)

    model_input = {
        'input_ids': input_ids,
        'position_ids': position_ids,
        'max_length': max_length,
        'use_cache': True
    }
    if verbose:
        print("Generate Example from:", model_input)
    with ctx:
        model_output = model.generate(**model_input)
    decoded = tokenizer.decode_batch(model_output.cpu().tolist())[0]
    decoded = decoded.replace(' ', '')

    if cfg.model.model_name in ENCODER_DECODER_BASED:
        text = f"Epoch {epoch} : {input_str}={decoded} v.s. {label_str} (label)"
    elif cfg.model.model_name in DECODER_BASED:
        text = f"Epoch {epoch} : {decoded} v.s. {label_str} (label)"
    else:
        raise ValueError(f"model_name: {cfg.model.model_name}")
    
    if verbose:
        print("Phase/Epoch:", phase.upper(), epoch, 
              "\nInput  :", input_str, 
              "\nLabel  :", label_str, 
              "\nModelOutput:", model_output, 
              "\nDecoded:", decoded)

    return input_str, label_str, decoded, text

def print_2D(model_inputs, pred, id_0):
    position_ids = model_inputs['position_ids'][:,0].cpu().numpy()
    print("Position  :", position_ids)
    width = position_ids[0][position_ids[0]>0].max() - position_ids[0][position_ids[0]>0].min()
    height = position_ids[1][position_ids[1]>0].max() - position_ids[1][position_ids[1]>0].min()
    
    lab = model_inputs['labels'][0, 1:]
    prediction = pred[0, :-1][lab != -100].cpu().numpy()[:-1].reshape(height, width) - id_0
    label = lab[lab != -100].cpu().numpy()[:-1].reshape(height, width) - id_0

    print("Prediction:")
    print(prediction)
    print("Label:")
    print(label)


def prepare_generation(model_inputs, tokenizer):
    pad_token_id = tokenizer.pad_token_id
    eq_token_id = tokenizer.token_to_id('=')
    id_0 = tokenizer.token_to_id('0')

    input_ids = model_inputs['input_ids']
    labels = model_inputs['labels']
    # attn_mask = model_inputs['attention_mask']
    _, max_length = input_ids.size()
    
    # prepare query_ids: before '='
    query_ids = []
    for elem in input_ids:
        query_ids.append(elem[:elem.eq(eq_token_id).nonzero().item()+1].tolist())
    max_query_length = max(len(elem) for elem in query_ids)
    # left-pad query_ids, prepare label_ids & prepare attn_mask_ids
    label_ids = []
    # attn_mask_ids = []
    # for (i, elem), lab, att in zip(enumerate(query_ids), labels, attn_mask):
    for (i, elem), lab in zip(enumerate(query_ids), labels):
        pad_length = max_query_length - len(elem)
        query_ids[i] = [pad_token_id] * pad_length + elem
        lab = lab.tolist()
        label_ids.append(lab[pad_length:] + lab[:pad_length])
        # att = att.tolist()
        # attn_mask_ids.append(att[pad_length:] + att[:pad_length])
    # make prepared_inputs
    prepared_inputs = {
        'input_ids': torch.LongTensor(query_ids).to(input_ids.device),
        'labels': torch.LongTensor(label_ids).to(input_ids.device),
        # 'attention_mask': torch.LongTensor(attn_mask_ids).to(input_ids.device),
        'max_length': max_length,
        'use_cache': True
    }
    # print("Prepared input_ids:", torch.tensor(query_ids[2]).numpy() - id_0)
    # label_ids_0 = [0 if l==-100 else l for l in label_ids[2]]
    # print("Prepared labels:", torch.tensor(label_ids_0).numpy() - id_0)
    # # print("Prepared attention_mask:", prepared_inputs['attention_mask'][2].cpu().numpy())
    # print("Prepared max_length:", prepared_inputs['max_length'])
    if 'position_ids' in model_inputs:
        prepared_inputs['position_ids'] = model_inputs['position_ids']
    return prepared_inputs

