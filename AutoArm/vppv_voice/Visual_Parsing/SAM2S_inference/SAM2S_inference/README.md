# SAM2S

### Data Preprocessing

Follow the data preprocessing instructions provided in the [ISINet](https://github.com/BCV-Uniandes/ISINet) repository. 

### Dataset Structure

After downloading, organize your data according to the following structure:

```
project_root/
└── datasets/
    └── VOS-Endovis18/
        └──  train/
        	└──  JPEGImages/
        	└──  Annotations/
        └──  valid/
        	└──  JPEGImages/
        	└──  Annotations/
        	└──  VOS/
```

## Evaluation

```
python tools/vos_inference.py --sam2_cfg configs/sam2.1/sam2.1_hiera_b+_512.yaml --sam2_checkpoint checkpoints/checkpoint_sam2s.pt --base_video_dir ./data/VOS-Endovis17/test/images --input_mask_dir ./data/VOS-Endovis17/test/vos/Annotations --output_mask_dir sam2_logs/configs/sam2s --gt_root ./data/VOS-Endovis17/test/masks --gpu_id 6 --prompt_type point --num_pts 3 --use_all_masks --apply_long_mem --use_image_feature_for_long_mem --use_cls_inference
```

