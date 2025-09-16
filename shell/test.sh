# CUDA_VISIBLE_DEVICES='0'
EXPID=$(date +"%Y%m%d_%H%M%S")
HOST='127.0.0.1'
PORT='2'
NUM_GPU=1

#============= 1 data============================
datasets=(
    dgm
)

datapath=(
    ./datasets/DGM4/metadata_split/bbc/
)

# ========== 2 config ==========

configs=(
CLIPB_16
)

# =========== 3 model ==================

model_names=(
    VLMS_MFND
)

exp_type=Testing

test_sets=(

    ./datasets/DGM4/metadata_split/bbc/test.json
)

checkpoints=(
results/20250609_compare/weibo/VLMS_MLP/log20250609_130845/checkpoint_best.pth
ckpt/Info-filter_Siglip_DGM4.pth
)

for d in "${!datasets[@]}"; do

    dataset=${datasets[$d]} 
    train_path="${datapath[$d]}train.json"
    test_path="${datapath[$d]}test.json"
    projectname="${dataset}"
    checkpoint="${checkpoints[$d]}"

    config="configs/VLM/CLIPB_16.yaml"

    for m in "${!model_names[@]}"; do
        model_name="${model_names[$m]}"

        if [ "$dataset" = "dgm" ] || [ "$dataset" = "mfc" ]; then
            echo "Processing dataset: $dataset"
            VLMS_CKPT=(
                ckpt/VLM/clip-vit-base-patch16
                # ckpt/siglip-base-patch16-224
                )
            ttags=(
                _clipB16  
                # _sigLIP
                )
        else
            echo "Processing dataset:  $dataset"
            VLMS_CKPT=(
                ckpt/chinese-clip-vit-base-patch16
                # ckpt/siglip-base-patch16-256-multilingual
                )
            ttags=(
                _clipB16_chinese  
                # _sigLIP_multilingual
            )
        fi
        for v in  "${!VLMS_CKPT[@]}"; do
            vlm_ckpt=${VLMS_CKPT[$v]} 
            ttag="${ttags[$v]}"
            # output_dir="./results/${exp_type}/${model_name}_${ttags[$v]}"  # output dir 
            output_dir="./results/${exp_type}/${dataset}/${model_name}_${ttag}"  # output dir 
            python train_test_main.py \
            --rank 0 \
            --log_num ${EXPID}\
            --dist-url tcp://${HOST}:101${PORT} \
            --world_size $NUM_GPU \
            --projectname $projectname \
            --baseconfig ./configs/base.yaml \
            --config $config \
            --dataset_name $dataset \
            --model_name $model_name \
            --txt_encoder $vlm_ckpt \
            --img_encoder $vlm_ckpt \
            --output_dir $output_dir \
            --ttag "_${config}${ttag}" \
            --train_file $train_path \
            --val_file $test_path \
            --checkpoint $checkpoint \
            --testing \
        
        done
    done
done
