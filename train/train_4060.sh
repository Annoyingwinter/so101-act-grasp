#!/usr/bin/env bash
# 在 Linux 4060 上训练。数据集和本目录一起拷过去：
#   scp -r E:\arm\datasets\grasp_cyl_clean E:\arm\configs\augment_preset.json E:\arm\train\train_4060.sh user@<linux>:~/arm/
# 用法：
#   bash train_4060.sh smolvla grasp_cyl_clean          # 从社区 SO-101 SmolVLA 微调（推荐）
#   bash train_4060.sh act     grasp_cyl_clean          # ACT 对照（小，本机 CPU 能实时跑）
#   STEPS=5000 BATCH=4 bash train_4060.sh smolvla grasp_cyl_clean
#   AUG=0 bash train_4060.sh act grasp_cube_v1          # 纯 ACT 基线：默认配置、不加增强（v1）
# 前提：lerobot 与本机同版本（commit fe1c545, v0.7.1），pip install -e ".[smolvla,dataset]"
set -euo pipefail

POLICY=${1:?policy: smolvla | act}
DATA=${2:?dataset name under ~/arm/}
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=${ROOT:-$HERE/$DATA}
PRESET=${PRESET:-$HERE/augment_preset.json}
OUT=${OUT:-$HERE/outputs/${POLICY}_${DATA}_$(date +%m%d_%H%M)}

# 增强预设 -> lerobot 参数（只改 augment_preset.json，不用改这里）
AUG_TFS=$(python3 -c "import json,sys;p=json.load(open(sys.argv[1]));print(json.dumps(p['tfs']))" "$PRESET")
AUG_MAX=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['max_num_transforms'])" "$PRESET")
AUG_ORD=$(python3 -c "import json,sys;print(str(json.load(open(sys.argv[1]))['random_order']).lower())" "$PRESET")

COMMON=(
  --dataset.repo_id=local/$DATA --dataset.root=$ROOT
  --policy.device=cuda --policy.push_to_hub=false
  --output_dir=$OUT --job_name=$(basename "$OUT")
  --save_freq=${SAVE:-5000}
)
# AUG=0：不做在线增强（基线版本，好和后续加增强的版本对比）
if [ "${AUG:-1}" != "0" ]; then
  COMMON+=(
    --dataset.image_transforms.enable=true
    --dataset.image_transforms.max_num_transforms=$AUG_MAX
    --dataset.image_transforms.random_order=$AUG_ORD
    "--dataset.image_transforms.tfs=$AUG_TFS"
  )
fi

case "$POLICY" in
  smolvla)
    # 社区模型相机键 camera1=俯视、camera2=腕部；清洗集里叫 top / wrist
    lerobot-train \
      --policy.path=Harrysunshine/so101-smolvla-sim-real-10task \
      '--rename_map={"observation.images.top":"observation.images.camera1","observation.images.wrist":"observation.images.camera2"}' \
      --batch_size=${BATCH:-8} --steps=${STEPS:-20000} \
      "${COMMON[@]}"
    ;;
  act)
    lerobot-train \
      --policy.type=act \
      --batch_size=${BATCH:-8} --steps=${STEPS:-50000} \
      "${COMMON[@]}"
    ;;
  *) echo "unknown policy $POLICY"; exit 1 ;;
esac
echo "done -> $OUT/checkpoints/last/pretrained_model"
