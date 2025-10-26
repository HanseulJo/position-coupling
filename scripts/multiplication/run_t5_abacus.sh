# 0221 update: when n_digit=1, we exclude 0. (i.e., we only consider 1-9.)
# 

cd ../..

n_train=10
n_test=30
m_train=10
m_test=30

n_layers=8
n_loops=1
n_heads=8

d_model=1024
# d_ff=2048
d_ff=1024
d_kv=$((d_model/n_heads)) 

# n_data=10240
# n_data=1024000
n_data=2048000

n_steps=100000

maxpos_d=100
maxpos_o=50

normpos=post
normtype=rmsnorm
init_scheme=deepnorm_straight

lr=0.00006


# prog_alpha=0.6

# for n_heads in 8 16 4; do
# d_kv=$((d_model/n_heads)) 
# for n_layers in 6; do
# for lr in 0.00006; do

# for padding in False; do

# for dtype in bfloat16 float16; do
## Multiplication Coupling, scratchpad ##

bs=1024  # 16600 MB
GROUP_NAME=Multiplication_N${n_train}_${n_test}_M${m_train}_${m_test}
EXP_NAME=abacus_noCoT_revall_noBOS_${n_layers}x${n_loops}L${n_heads}H${d_model}d_N${n_data}BS${bs}LR${lr}_NORM${normpos}${normtype}_INIT${init_scheme}_LASTffnlinear_cleanNormalizedInput
python run_parallel.py \
    --group_name $GROUP_NAME \
    --exp_name $EXP_NAME \
    --seeds 0  \
    --seeds_data 0  \
    --devices 4 \
    --num_exp_per_device 1 \
    --overrides \
        model.position_encoding_type=abacus \
        model.num_layers=$n_layers \
        model.num_loops=$n_loops \
        model.num_heads=$n_heads \
        model.normalization_layer=$normtype \
        model.layer_norm_position=$normpos \
        model.normalize_input=True \
        model.initialization_scheme=$init_scheme \
        model.d_model=$d_model \
        model.d_ff=$d_ff \
        model.d_kv=$d_kv \
        model.n_positions=$((maxpos_d+1)) \
        model.injection_type=add \
        model.injection_initial_type=embed \
        model.pre_lm_layer=ffn \
        model.pre_lm_adapter=linear \
        task=multiplication \
        task.bos=false \
        task.reverse_input=true \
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
    --seeds 0  \
    --seeds_data 0  \
    --devices 4 \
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
        task=multiplication \
        task.bos=false \
        task.reverse_input=true \
        task.reverse_output=True \
        task.val_long.n_data=1000 \
        training.batch_size_eval=50




GROUP_NAME=Multiplication_N${n_train}_${n_test}_M${m_train}_${m_test}
EXP_NAME=abacus_noCoT_revall_noBOS_${n_layers}x${n_loops}L${n_heads}H${d_model}d_N${n_data}BS${bs}LR${lr}_NORM${normpos}${normtype}_INIT${init_scheme}_LASTffnlinear_cleanNormalizedInput
python run_parallel.py \
    --group_name $GROUP_NAME \
    --exp_name $EXP_NAME \
    --seeds 0  \
    --seeds_data 0  \
    --devices 4 \
    --num_exp_per_device 1 \
    --overrides \
        model.position_encoding_type=abacus \
        model.num_layers=$n_layers \
        model.num_loops=$n_loops \
        model.num_heads=$n_heads \
        model.normalization_layer=$normtype \
        model.layer_norm_position=$normpos \
        model.normalize_input=False \
        model.initialization_scheme=$init_scheme \
        model.d_model=$d_model \
        model.d_ff=$d_ff \
        model.d_kv=$d_kv \
        model.n_positions=$((maxpos_d+1)) \
        model.injection_type=add \
        model.injection_initial_type=embed \
        model.pre_lm_layer=ffn \
        model.pre_lm_adapter=linear \
        task=multiplication \
        task.bos=false \
        task.reverse_input=true \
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
    --seeds 0  \
    --seeds_data 0  \
    --devices 4 \
    --num_exp_per_device 1 \
    --min_n_digits_1 1 \
    --max_n_digits_1 30 \
    --min_n_digits_2 1 \
    --max_n_digits_2 30 \
    --step_digits_1 1 \
    --step_digits_2 1 \
    --compile \
    --overrides \
        ++best=False \
        task=multiplication \
        task.bos=false \
        task.reverse_input=true \
        task.reverse_output=True \
        task.val_long.n_data=1000 \
        training.batch_size_eval=50

