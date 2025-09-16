EXPID=$(date +"%Y%m%d_%H%M%S")
HOST='127.0.0.1'

PORT='0'
NUM_GPU=1

#============= 1 data============================
datasets=(
    dgm
    mfc
    weibo
    weibo21
)

datapath=(
    ./datasets/DGM4/metadata_split/bbc/
    ./datasets/MFC/json/balance/
    ./datasets/weibo/
    ./datasets/weibo21/data/
)

# ========== 2 config ==========

configs=(
CLIPB_16
)

#=========== 3 model ==================

model_names=(
    VLMS_MFND
)


# ========= exp. setting 

exp_type=202507015TSNE

for d in "${!datasets[@]}"; do

    dataset=${datasets[$d]} #配置文件
    # train_path="${datapath[$d]}train.json"
    train_path="${datapath[$d]}test.json"
    test_path="${datapath[$d]}test.json"
    projectname="${dataset}"

    for c in "${!configs[@]}"; do
        config="${configs[$c]}" #配置文件

        for m in "${!model_names[@]}"; do
            model_name="${model_names[$m]}"
            # model_name="${model_names[$m]}"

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
                vlm_ckpt=${VLMS_CKPT[$v]} #预训练模型权重
                ttag="${ttags[$v]}"
                output_dir="./results/${exp_type}/${dataset}/${config}/${model_name}_${ttags[$v]}"  # output dir 

                python train_test_main.py \
                --rank 0 \
                --log_num ${EXPID}\
                --dist-url tcp://${HOST}:101${PORT} \
                --world_size $NUM_GPU \
                --projectname $projectname \
                --baseconfig ./configs/base.yaml \
                --config "configs/VLM/${config}.yaml" \
                --dataset_name $dataset \
                --model_name $model_name \
                --txt_encoder $vlm_ckpt \
                --img_encoder $vlm_ckpt \
                --output_dir $output_dir \
                --ttag "_${config}${ttag}" \
                --train_file $train_path \
                --val_file $test_path \

            done
        done
    done
done

