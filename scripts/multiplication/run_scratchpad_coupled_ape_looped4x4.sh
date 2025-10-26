cd ../..

n_train=10
n_test=30
m_train=10
m_test=30

n_layers=4
# n_heads=4
n_loops=4

d_model=1024
d_ff=2048
# d_kv=$((d_model/n_heads)) 

# n_data=12800
n_data=1024000
# bs=128

maxpos_d=70
maxpos_o=35

normpos=pre
normtype=rmsnorm

## Multiplication Coupling, scratchpad ##

# seeds 0 1
for n_heads in 4 8; do
d_kv=$((d_model/n_heads)) 
for lr in 0.00005 0.00003; do
bs=512
GROUP_NAME=Multiplication_N${n_train}_${n_test}_M${m_train}_${m_test}
EXP_NAME=coupled_noCoT_${n_layers}x${n_loops}L${n_heads}H${d_model}d_N${n_data}BS${bs}LR${lr}_NORM${normpos}${normtype}
python run_parallel.py \
    --group_name $GROUP_NAME \
    --exp_name $EXP_NAME \
    --seeds 0 1 \
    --seeds_data 0 1 \
    --devices 4 5 6 7 \
    --num_exp_per_device 1 \
    --overrides \
        model.position_encoding_type=abs_learned \
        model.num_layers=$n_layers \
        model.num_heads=$n_heads \
        model.num_loops=$n_loops \
        model.normalization_layer=$normtype \
        model.layer_norm_position=$normpos \
        model.feed_forward_proj=gated-gelu \
        model.d_model=$d_model \
        model.d_ff=$d_ff \
        model.d_kv=$d_kv \
        model.n_positions=$((maxpos_d+1)) \
        model.loss_reduction=none \
        task=multiplication_coupled \
        task.reverse_input=False \
        task.reverse_output=True \
        task.padding=False \
        task.max_position=$maxpos_d \
        task.train.min_n_digits_1=1 \
        task.train.max_n_digits_1=$n_train \
        task.train.min_n_digits_2=1 \
        task.train.max_n_digits_2=$m_train \
        task.train.n_data=$n_data \
        task.val.min_n_digits_1=1 \
        task.val.max_n_digits_1=$n_train \
        task.val.min_n_digits_2=1 \
        task.val.max_n_digits_2=$m_train \
        task.val.n_data=1000 \
        task.val_long_first.min_n_digits_1=$((n_train+1)) \
        task.val_long_first.max_n_digits_1=$n_test \
        task.val_long_first.min_n_digits_2=1 \
        task.val_long_first.max_n_digits_2=$m_train \
        task.val_long_first.n_data=1000 \
        task.val_long_second.min_n_digits_1=1 \
        task.val_long_second.max_n_digits_1=$n_train \
        task.val_long_second.min_n_digits_2=$((m_train+1)) \
        task.val_long_second.max_n_digits_2=$m_test \
        task.val_long_second.n_data=1000 \
        task.val_long.min_n_digits_1=$((n_train+1)) \
        task.val_long.max_n_digits_1=$n_test \
        task.val_long.min_n_digits_2=$((m_train+1)) \
        task.val_long.max_n_digits_2=$m_test \
        task.val_long.n_data=1000 \
        training.batch_size_train=$bs \
        training.batch_size_eval=10 \
        training.n_steps=200000 \
        training.optimizer.lr=$lr \
        training.optimizer.weight_decay=0 

python evaluate_model_parallel.py \
    --runner_name evaluate_model_multiplication \
    --group_name $GROUP_NAME \
    --exp_name $EXP_NAME \
    --seeds 0 1 \
    --seeds_data 0 1 \
    --devices 4 5 6 7 \
    --num_exp_per_device 1 \
    --min_n_digits_1 1 \
    --max_n_digits_1 30 \
    --min_n_digits_2 1 \
    --max_n_digits_2 30 \
    --step_digits_1 1 \
    --step_digits_1 1 \
    --compile \
    --overrides \
        ++best=True \
        task=multiplication_coupled \
        task.reverse_input=False \
        task.reverse_output=True \
        task.padding=False \
        task.val_long.n_data=1000 \
        training.batch_size_eval=5 

bs=128
GROUP_NAME=MultiplicationScratchpad_N${n_train}_${n_test}_M${m_train}_${m_test}
EXP_NAME=coupled_${n_layers}x${n_loops}L${n_heads}H${d_model}d_N${n_data}BS${bs}LR${lr}_NORM${normpos}${normtype}
python run_parallel.py \
    --group_name $GROUP_NAME \
    --exp_name $EXP_NAME \
    --seeds 0 1 \
    --seeds_data 0 1 \
    --devices 4 5 6 7 \
    --num_exp_per_device 1 \
    --overrides \
        model.position_encoding_type=abs_learned \
        model.num_layers=$n_layers \
        model.num_heads=$n_heads \
        model.num_loops=$n_loops \
        model.normalization_layer=$normtype \
        model.layer_norm_position=$normpos \
        model.feed_forward_proj=gated-gelu \
        model.d_model=$d_model \
        model.d_ff=$d_ff \
        model.d_kv=$d_kv \
        model.n_positions=$((maxpos_d+1)) \
        model.d_positions=3 \
        model.share_pe=False \
        model.loss_reduction=none \
        task=multiplication_scratchpad_coupled \
        task.reverse_input=False \
        task.reverse_output=True \
        task.padding=False \
        task.max_position_digits=$maxpos_d \
        task.max_position_operands=$maxpos_o \
        task.train.min_n_digits_1=1 \
        task.train.max_n_digits_1=$n_train \
        task.train.min_n_digits_2=1 \
        task.train.max_n_digits_2=$m_train \
        task.train.n_data=$n_data \
        task.val.min_n_digits_1=1 \
        task.val.max_n_digits_1=$n_train \
        task.val.min_n_digits_2=1 \
        task.val.max_n_digits_2=$m_train \
        task.val.n_data=1000 \
        task.val_long_first.min_n_digits_1=$((n_train+1)) \
        task.val_long_first.max_n_digits_1=$n_test \
        task.val_long_first.min_n_digits_2=1 \
        task.val_long_first.max_n_digits_2=$m_train \
        task.val_long_first.n_data=1000 \
        task.val_long_second.min_n_digits_1=1 \
        task.val_long_second.max_n_digits_1=$n_train \
        task.val_long_second.min_n_digits_2=$((m_train+1)) \
        task.val_long_second.max_n_digits_2=$m_test \
        task.val_long_second.n_data=1000 \
        task.val_long.min_n_digits_1=$((n_train+1)) \
        task.val_long.max_n_digits_1=$n_test \
        task.val_long.min_n_digits_2=$((m_train+1)) \
        task.val_long.max_n_digits_2=$m_test \
        task.val_long.n_data=1000 \
        training.batch_size_train=$bs \
        training.batch_size_eval=10 \
        training.n_steps=200000 \
        training.optimizer.lr=$lr \
        training.optimizer.weight_decay=0 

python evaluate_model_parallel.py \
    --runner_name evaluate_model_multiplication \
    --group_name $GROUP_NAME \
    --exp_name $EXP_NAME \
    --seeds 0 1 \
    --seeds_data 0 1 \
    --devices 4 5 6 7 \
    --num_exp_per_device 1 \
    --min_n_digits_1 1 \
    --max_n_digits_1 30 \
    --min_n_digits_2 1 \
    --max_n_digits_2 30 \
    --step_digits_1 1 \
    --step_digits_1 1 \
    --compile \
    --overrides \
        ++best=True \
        ++model.d_positions=3 \
        ++model.share_pe=False \
        task=multiplication_scratchpad_coupled \
        task.reverse_input=False \
        task.reverse_output=True \
        task.padding=False \
        task.val_long.n_data=1000 \
        training.batch_size_eval=5 
done
done



# seeds 2 3
for n_heads in 4 8; do
d_kv=$((d_model/n_heads)) 
for lr in 0.00005 0.00003; do
bs=512
GROUP_NAME=Multiplication_N${n_train}_${n_test}_M${m_train}_${m_test}
EXP_NAME=coupled_noCoT_${n_layers}x${n_loops}L${n_heads}H${d_model}d_N${n_data}BS${bs}LR${lr}_NORM${normpos}${normtype}
python run_parallel.py \
    --group_name $GROUP_NAME \
    --exp_name $EXP_NAME \
    --seeds 2 3 \
    --seeds_data 0 1 \
    --devices 4 5 6 7 \
    --num_exp_per_device 1 \
    --overrides \
        model.position_encoding_type=abs_learned \
        model.num_layers=$n_layers \
        model.num_heads=$n_heads \
        model.num_loops=$n_loops \
        model.normalization_layer=$normtype \
        model.layer_norm_position=$normpos \
        model.feed_forward_proj=gated-gelu \
        model.d_model=$d_model \
        model.d_ff=$d_ff \
        model.d_kv=$d_kv \
        model.n_positions=$((maxpos_d+1)) \
        model.loss_reduction=none \
        task=multiplication_coupled \
        task.reverse_input=False \
        task.reverse_output=True \
        task.padding=False \
        task.max_position=$maxpos_d \
        task.train.min_n_digits_1=1 \
        task.train.max_n_digits_1=$n_train \
        task.train.min_n_digits_2=1 \
        task.train.max_n_digits_2=$m_train \
        task.train.n_data=$n_data \
        task.val.min_n_digits_1=1 \
        task.val.max_n_digits_1=$n_train \
        task.val.min_n_digits_2=1 \
        task.val.max_n_digits_2=$m_train \
        task.val.n_data=1000 \
        task.val_long_first.min_n_digits_1=$((n_train+1)) \
        task.val_long_first.max_n_digits_1=$n_test \
        task.val_long_first.min_n_digits_2=1 \
        task.val_long_first.max_n_digits_2=$m_train \
        task.val_long_first.n_data=1000 \
        task.val_long_second.min_n_digits_1=1 \
        task.val_long_second.max_n_digits_1=$n_train \
        task.val_long_second.min_n_digits_2=$((m_train+1)) \
        task.val_long_second.max_n_digits_2=$m_test \
        task.val_long_second.n_data=1000 \
        task.val_long.min_n_digits_1=$((n_train+1)) \
        task.val_long.max_n_digits_1=$n_test \
        task.val_long.min_n_digits_2=$((m_train+1)) \
        task.val_long.max_n_digits_2=$m_test \
        task.val_long.n_data=1000 \
        training.batch_size_train=$bs \
        training.batch_size_eval=10 \
        training.n_steps=200000 \
        training.optimizer.lr=$lr \
        training.optimizer.weight_decay=0 

python evaluate_model_parallel.py \
    --runner_name evaluate_model_multiplication \
    --group_name $GROUP_NAME \
    --exp_name $EXP_NAME \
    --seeds 2 3 \
    --seeds_data 0 1 \
    --devices 4 5 6 7 \
    --num_exp_per_device 1 \
    --min_n_digits_1 1 \
    --max_n_digits_1 30 \
    --min_n_digits_2 1 \
    --max_n_digits_2 30 \
    --step_digits_1 1 \
    --step_digits_1 1 \
    --compile \
    --overrides \
        ++best=True \
        task=multiplication_coupled \
        task.reverse_input=False \
        task.reverse_output=True \
        task.padding=False \
        task.val_long.n_data=1000 \
        training.batch_size_eval=5 

bs=128
GROUP_NAME=MultiplicationScratchpad_N${n_train}_${n_test}_M${m_train}_${m_test}
EXP_NAME=coupled_${n_layers}x${n_loops}L${n_heads}H${d_model}d_N${n_data}BS${bs}LR${lr}_NORM${normpos}${normtype}
python run_parallel.py \
    --group_name $GROUP_NAME \
    --exp_name $EXP_NAME \
    --seeds 2 3 \
    --seeds_data 0 1 \
    --devices 4 5 6 7 \
    --num_exp_per_device 1 \
    --overrides \
        model.position_encoding_type=abs_learned \
        model.num_layers=$n_layers \
        model.num_heads=$n_heads \
        model.num_loops=$n_loops \
        model.normalization_layer=$normtype \
        model.layer_norm_position=$normpos \
        model.feed_forward_proj=gated-gelu \
        model.d_model=$d_model \
        model.d_ff=$d_ff \
        model.d_kv=$d_kv \
        model.n_positions=$((maxpos_d+1)) \
        model.d_positions=3 \
        model.share_pe=False \
        model.loss_reduction=none \
        task=multiplication_scratchpad_coupled \
        task.reverse_input=False \
        task.reverse_output=True \
        task.padding=False \
        task.max_position_digits=$maxpos_d \
        task.max_position_operands=$maxpos_o \
        task.train.min_n_digits_1=1 \
        task.train.max_n_digits_1=$n_train \
        task.train.min_n_digits_2=1 \
        task.train.max_n_digits_2=$m_train \
        task.train.n_data=$n_data \
        task.val.min_n_digits_1=1 \
        task.val.max_n_digits_1=$n_train \
        task.val.min_n_digits_2=1 \
        task.val.max_n_digits_2=$m_train \
        task.val.n_data=1000 \
        task.val_long_first.min_n_digits_1=$((n_train+1)) \
        task.val_long_first.max_n_digits_1=$n_test \
        task.val_long_first.min_n_digits_2=1 \
        task.val_long_first.max_n_digits_2=$m_train \
        task.val_long_first.n_data=1000 \
        task.val_long_second.min_n_digits_1=1 \
        task.val_long_second.max_n_digits_1=$n_train \
        task.val_long_second.min_n_digits_2=$((m_train+1)) \
        task.val_long_second.max_n_digits_2=$m_test \
        task.val_long_second.n_data=1000 \
        task.val_long.min_n_digits_1=$((n_train+1)) \
        task.val_long.max_n_digits_1=$n_test \
        task.val_long.min_n_digits_2=$((m_train+1)) \
        task.val_long.max_n_digits_2=$m_test \
        task.val_long.n_data=1000 \
        training.batch_size_train=$bs \
        training.batch_size_eval=10 \
        training.n_steps=200000 \
        training.optimizer.lr=$lr \
        training.optimizer.weight_decay=0 

python evaluate_model_parallel.py \
    --runner_name evaluate_model_multiplication \
    --group_name $GROUP_NAME \
    --exp_name $EXP_NAME \
    --seeds 2 3 \
    --seeds_data 0 1 \
    --devices 4 5 6 7 \
    --num_exp_per_device 1 \
    --min_n_digits_1 1 \
    --max_n_digits_1 30 \
    --min_n_digits_2 1 \
    --max_n_digits_2 30 \
    --step_digits_1 1 \
    --step_digits_1 1 \
    --compile \
    --overrides \
        ++best=True \
        ++model.d_positions=3 \
        ++model.share_pe=False \
        task=multiplication_scratchpad_coupled \
        task.reverse_input=False \
        task.reverse_output=True \
        task.padding=False \
        task.val_long.n_data=1000 \
        training.batch_size_eval=5 
done
done