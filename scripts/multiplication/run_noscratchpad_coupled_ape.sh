cd ../..

n_train=10
n_test=30
m_train=10
m_test=30

n_layers=6
n_loops=1
n_heads=8
# n_layers=4
# n_loops=1
# n_heads=4

# lr=0.00003
# wd=0.01
d_model=1024
d_ff=2048
d_kv=$((d_model/n_heads)) 

# n_data=10240
n_data=2048000

n_steps=200000

maxpos_d=100
maxpos_o=50

normpos=pre_post
normtype=rmsnorm
init_scheme=deepnorm_straight



## Multiplication Coupling, no scratchpad ##

for wd in 0 0.01; do
for lr in 0.00003 0.00005; do 

bs=2048 
GROUP_NAME=Multiplication_N${n_train}_${n_test}_M${m_train}_${m_test}_PyTorchAttention
# EXP_NAME=Test_PTA1
EXP_NAME=coupled_noCoT_PTA_${n_layers}x${n_loops}L${n_heads}H${d_model}d_N${n_data}BS${bs}LR${lr}WD${wd}
python run_parallel.py \
    --group_name $GROUP_NAME \
    --exp_name $EXP_NAME \
    --seeds 0 1 \
    --seeds_data 0 \
    --devices 0 1 \
    --num_exp_per_device 1 \
    --overrides \
        model.position_encoding_type=abs_learned \
        model.attention_type=pytorch \
        model.num_layers=$n_layers \
        model.num_loops=$n_loops \
        model.num_heads=$n_heads \
        model.normalization_layer=$normtype \
        model.layer_norm_position=$normpos \
        model.normalize_input=true \
        model.initialization_scheme=$init_scheme \
        model.d_model=$d_model \
        model.d_ff=$d_ff \
        model.d_kv=$d_kv \
        model.n_positions=$((maxpos_d+1)) \
        model.injection_type=null \
        model.injection_initial_type=null \
        model.pre_lm_layer=null \
        model.use_labels=true \
        task=multiplication_coupled \
        task.bos=true \
        task.reverse_input=false \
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
        task.val_long_first.min_n_digits_1=$((n_train+1)) \
        task.val_long_first.max_n_digits_1=$n_test \
        task.val_long_first.min_n_digits_2=1 \
        task.val_long_first.max_n_digits_2=$m_train \
        task.val_long_second.min_n_digits_1=1 \
        task.val_long_second.max_n_digits_1=$n_train \
        task.val_long_second.min_n_digits_2=$((m_train+1)) \
        task.val_long_second.max_n_digits_2=$m_test \
        task.val_long.min_n_digits_1=$((n_train+1)) \
        task.val_long.max_n_digits_1=$n_test \
        task.val_long.min_n_digits_2=$((m_train+1)) \
        task.val_long.max_n_digits_2=$m_test \
        training.batch_size_train=$bs \
        training.n_steps=$n_steps \
        training.optimizer.lr=$lr \


python evaluate_model_parallel.py \
    --runner_name evaluate_model_multiplication \
    --group_name $GROUP_NAME \
    --exp_name $EXP_NAME \
    --seeds 0 1 \
    --seeds_data 0 \
    --devices 0 1 \
    --num_exp_per_device 1 \
    --min_n_digits_1 1 \
    --max_n_digits_1 30 \
    --min_n_digits_2 1 \
    --max_n_digits_2 30 \
    --step_digits_1 1 \
    --step_digits_1 1 \
    --compile \
    --overrides \
        ++best=False \
        task=multiplication_coupled \
        task.bos=true \
        task.reverse_input=false \
        task.reverse_output=true \
        task.val_long.n_data=1000 \
        training.batch_size_eval=5

done
done