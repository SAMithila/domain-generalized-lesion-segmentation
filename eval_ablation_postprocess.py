import sys
sys.path.insert(0, '/home/samia/MedSAM')
import cv2, numpy as np, torch
from unet_model import UNet
from data_loader_single import SegmentationDataset, test_transform
from torch.utils.data import DataLoader
from sklearn.metrics import jaccard_score

def keep_largest(mask):
    if mask.sum()==0: return mask
    n,l,s,_=cv2.connectedComponentsWithStats(mask.astype('uint8'),connectivity=8)
    if n<=1: return mask
    return (l==1+s[1:,cv2.CC_STAT_AREA].argmax()).astype('uint8')

def pp(prob): return keep_largest((prob>0.5).astype('uint8'))

def iou_dice(p,g):
    if g.sum()==0 or p.sum()==0: return 0.0,0.0
    i=jaccard_score(g.flatten(),p.flatten(),average='binary',pos_label=1,zero_division=0)
    return i, 2*i/(1+i)

def eval_ckpt(ckpt, img_dir, msk_dir, is_ph2):
    DEVICE=torch.device('cuda')
    model=UNet(n_channels=3,n_classes=1).to(DEVICE)
    model.load_state_dict(torch.load(ckpt,map_location=DEVICE))
    model.eval()
    ds=SegmentationDataset(img_dir,msk_dir,transform=test_transform,is_ph2=is_ph2)
    loader=DataLoader(ds,batch_size=1,shuffle=False)
    ious,dices=[],[]
    with torch.no_grad():
        for imgs,masks in loader:
            imgs=imgs.to(DEVICE).float()
            out=model(imgs)
            prob=torch.sigmoid(out[0] if isinstance(out,tuple) else out)\
                 .squeeze().cpu().numpy()
            gt=(masks.squeeze().numpy()>0).astype('uint8')
            i,d=iou_dice(pp(prob),gt)
            ious.append(i); dices.append(d)
    return np.mean(ious),np.std(ious),np.mean(dices),np.std(dices)

BASE    = '/home/samia/MedSAM/weights/ablation_medsam'
ISIC_T  = '/home/samia/MedSAM/data/isic2018/sub_test/images'
ISIC_M  = '/home/samia/MedSAM/data/isic2018/sub_test/masks'
PH2_T   = '/home/samia/MedSAM/data/ph2/sub_test/images'
PH2_M   = '/home/samia/MedSAM/data/ph2/sub_test/masks'
LAMBDAS = [0.01, 0.05, 0.1, 0.3, 0.5, 1.0, 2.0]
SEEDS   = [42, 123, 456]

print("\nAblation Results WITH Post-processing")
print("="*75)
print(f"{'λ':>6} | {'ISIC IoU':>16} | {'ISIC Dice':>16} | "
      f"{'PH2 IoU':>16} | {'PH2 Dice':>16}")
print("-"*75)

latex_rows = []
out_file = open('/home/samia/MedSAM/results/ablation_postprocess_results.txt','w')
out_file.write("Ablation Post-processing Results\n"+"="*50+"\n")

for lam in LAMBDAS:
    ii_list,id_list,pi_list,pd_list=[],[],[],[]
    for seed in SEEDS:
        ckpt=f'{BASE}/unet_medsam_lambda{lam}_seed{seed}_best.pth'
        try:
            ii,_,id_,_=eval_ckpt(ckpt,ISIC_T,ISIC_M,False)
            pi,_,pd_,_=eval_ckpt(ckpt,PH2_T, PH2_M, True)
            ii_list.append(ii); id_list.append(id_)
            pi_list.append(pi); pd_list.append(pd_)
        except Exception as e:
            print(f"  Skip λ={lam} seed={seed}: {e}")

    if ii_list:
        ii=np.mean(ii_list); ii_s=np.std(ii_list)
        id_=np.mean(id_list); id_s=np.std(id_list)
        pi=np.mean(pi_list);  pi_s=np.std(pi_list)
        pd_=np.mean(pd_list); pd_s=np.std(pd_list)
        print(f"{lam:>6} | {ii:.3f}±{ii_s:.3f} | {id_:.3f}±{id_s:.3f} | "
              f"{pi:.3f}±{pi_s:.3f} | {pd_:.3f}±{pd_s:.3f}")
        out_file.write(f"λ={lam}: ISIC IoU={ii:.4f}±{ii_s:.4f} "
                       f"Dice={id_:.4f}±{id_s:.4f} | "
                       f"PH2 IoU={pi:.4f}±{pi_s:.4f} "
                       f"Dice={pd_:.4f}±{pd_s:.4f}\n")
        latex_rows.append(
            f"{lam} & {ii:.3f}~$\\pm$~{ii_s:.3f} & {id_:.3f}~$\\pm$~{id_s:.3f}"
            f" & {pi:.3f}~$\\pm$~{pi_s:.3f} & {pd_:.3f}~$\\pm$~{pd_s:.3f} \\\\")

out_file.close()
print("\nLaTeX rows:")
for row in latex_rows:
    print(row)
print("\nSaved to results/ablation_postprocess_results.txt")
