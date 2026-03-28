#!/bin/bash
set -e

MEDSAM_CKPT="/home/samia/MedSAM/work_dir/MedSAM/medsam_vit_b.pth"
RESULTS_FILE="/home/samia/MedSAM/results/kshot_results.txt"
mkdir -p /home/samia/MedSAM/results

echo "K-shot Scaling Results (ISIC->PH2, lambda=0.01)" > ${RESULTS_FILE}
echo "================================================" >> ${RESULTS_FILE}
date >> ${RESULTS_FILE}

# ── Step 1: Create k-shot data folders ──────────────────────────────────
echo "Setting up k-shot data folders..."

for K in 1 5 10 20; do
    ISIC_KDIR="/home/samia/MedSAM/data/isic2018/kshot/k${K}"
    mkdir -p ${ISIC_KDIR}/images ${ISIC_KDIR}/masks

    if [ "$K" -le 10 ]; then
        ls /home/samia/MedSAM/data/isic2018/sub_train/images/*.jpg \
            | sort | head -${K} | while read f; do
            fname=$(basename $f)
            cp $f ${ISIC_KDIR}/images/
            cp /home/samia/MedSAM/data/isic2018/sub_train/masks/gt_${fname/.jpg/.png} \
               ${ISIC_KDIR}/masks/
        done
    else
        # K=20: all 10 from sub_train + 10 from sub_val
        cp /home/samia/MedSAM/data/isic2018/sub_train/images/*.jpg \
           ${ISIC_KDIR}/images/
        cp /home/samia/MedSAM/data/isic2018/sub_train/masks/*.png \
           ${ISIC_KDIR}/masks/
        ls /home/samia/MedSAM/data/isic2018/sub_val/images/*.jpg \
            | sort | head -10 | while read f; do
            fname=$(basename $f)
            cp $f ${ISIC_KDIR}/images/
            cp /home/samia/MedSAM/data/isic2018/sub_val/masks/gt_${fname/.jpg/.png} \
               ${ISIC_KDIR}/masks/
        done
    fi
    echo "ISIC k=${K}: $(ls ${ISIC_KDIR}/images | wc -l) images ready"
done

echo "Data folders ready."
echo ""

# ── Step 2: Train + evaluate all K and seeds ────────────────────────────
for K in 1 5 10 20; do
    for SEED in 42 123 456; do
        echo "=============================="
        echo " K=${K}  seed=${SEED}"
        echo "=============================="

        OUTDIR="/home/samia/MedSAM/weights/kshot/k${K}_seed${SEED}"
        mkdir -p ${OUTDIR}

        # Train
        python /home/samia/MedSAM/train_unet_with_medsam.py \
            --data_dir /home/samia/MedSAM/data/isic2018/kshot/k${K} \
            --output_dir ${OUTDIR} \
            --medsam_checkpoint ${MEDSAM_CKPT} \
            --lambda_reg 0.01 \
            --epochs 200 \
            --batch_size 4 \
            --lr 1e-4 \
            --seed ${SEED} \
            --device cuda

        # Find best model checkpoint
        BEST_MODEL="${OUTDIR}/unet_medsam_lambda0.01_seed${SEED}_best.pth"
        if [ ! -f "${BEST_MODEL}" ]; then
            # fallback: find whatever pth file was saved
            BEST_MODEL=$(ls ${OUTDIR}/*.pth | head -1)
        fi

        echo "" >> ${RESULTS_FILE}
        echo "K=${K} seed=${SEED}" >> ${RESULTS_FILE}
        echo "  Model: ${BEST_MODEL}" >> ${RESULTS_FILE}

        # Evaluate on ISIC test (in-domain)
        echo "  --- ISIC Test (in-domain) ---" >> ${RESULTS_FILE}
        python /home/samia/MedSAM/eval_kshot.py \
            --model_path ${BEST_MODEL} \
            --dataset isic \
            --device cuda >> ${RESULTS_FILE} 2>&1

        # Evaluate on PH2 test (cross-domain)
        echo "  --- PH2 Test (cross-domain) ---" >> ${RESULTS_FILE}
        python /home/samia/MedSAM/eval_kshot.py \
            --model_path ${BEST_MODEL} \
            --dataset ph2 \
            --device cuda >> ${RESULTS_FILE} 2>&1

        echo "------" >> ${RESULTS_FILE}
        echo "Done K=${K} seed=${SEED}"
    done
done

echo ""
echo "All experiments complete!"
echo "Results saved to ${RESULTS_FILE}"
cat ${RESULTS_FILE}
