# Subject-Level AGIQA Quality Model

This folder contains a minimal PyTorch implementation of a subject-level AGIQA
scoring head:

```text
Input:  generated image features + prompt features
Output: subject-aware quality score
```

The implementation deliberately separates encoders from the scoring head. You
can plug in CLIP-ViT, Swin, Vision Mamba, CLIP text, BERT, Text Mamba, or any
other encoder as long as you provide these tensors:

```python
v_global   # [B, D_img]     global image feature
v_patch    # [B, N, D_img]  patch tokens
t_global   # [B, D_txt]     full prompt feature
t_subject  # [B, K, D_txt]  subject-word features
```

## Key Design

The model does not take fixed patches as subject
features. It first pools patch tokens into subject regions:

```text
patch tokens + subject text feature
  -> subject-conditioned soft attention pooling
  -> subject region feature
```

Then it fuses:

```text
global image quality feature
+ pooled subject quality feature
  -> semantic quality branch

global / subject MA-CLIP magnitude cues
  -> magnitude quality branch

prompt feature as Q, global image feature as K/V
  -> global semantic consistency branch

prompt feature as Q, patch image features as K/V
  -> patch semantic consistency branch

global consistency feature + patch consistency feature
  -> top-k expert consistency regressor
  -> consistency score

semantic score + magnitude score + consistency score
  -> adaptive score fusion
  -> final quality score
```

The magnitude cue follows the idea from "Beyond Cosine Similarity: Magnitude-
Aware CLIP for No-Reference Image Quality Assessment": CLIP feature magnitude
contains quality-related information that cosine normalization discards. The
implementation computes:

```text
abs(CLIP feature)
  -> per-sample std normalization
  -> Box-Cox transform, default lambda = 0.5
  -> mean magnitude cue
```

The semantic branch regressor receives:

```text
q_global
q_subject_pool
```

The magnitude branch receives:

```text
global_magnitude
mean_subject_magnitude
worst_subject_magnitude
```

The consistency branch receives:

```text
prompt_global as Q, image_global as K/V
prompt_global as Q, image_patches as K/V
```

The three branch scores are fused after all are mapped to `[0, 5]`:

```text
final_score =
  w_semantic * semantic_score
  + w_magnitude * magnitude_score
  + w_consistency * consistency_score
```

## Files

- `subject_agiqa/model.py`: subject-level quality model.
- `subject_agiqa/clip_encoder.py`: CLIP global image, patch image, global text,
  and subject text feature encoder.
- `subject_agiqa/clipencoder.py`: alias compatible with the requested
  `clipencoder` naming.
- `subject_agiqa/clip_subject_model.py`: end-to-end CLIP + subject-level AGIQA
  model.
- `subject_agiqa/dataset.py`: CSV dataset compatible with the CIANet-style
  AGIQA split files.
- `subject_agiqa/losses.py`: MOS loss plus optional auxiliary losses.
- `examples/run_dummy.py`: random-tensor smoke test.
- `examples/run_clip_forward.py`: CLIP forward smoke test.
- `train_clip_subject_agiqa.py`: minimal training entry.

## Run

```bash
python examples/run_dummy.py
```

CLIP end-to-end forward:

```bash
python examples/run_clip_forward.py
```

Minimal training command:

```bash
LD_LIBRARY_PATH=/usr/local/lib:${LD_LIBRARY_PATH} python train_clip_subject_agiqa.py \
  --train-csv datasets/cv_folds/2023_cqupt_subjects/fold_0/agiqa_2023_cqupt_train.csv \
  --val-csv datasets/cv_folds/2023_cqupt_subjects/fold_0/agiqa_2023_cqupt_test.csv \
  --image-root /path/to/AIGCIQA2023/images/allimg \
  --clip-net ViT-B/32 \
  --batch-size 16 \
  --boxcox-lambda 0.5
```

Current training uses only CLIP subject-to-patch soft attention. No OWL-ViT,
GroundingDINO, SAM, cached masks, or external region selection is used:

```text
attn = softmax((V_patch @ t_subject) / tau)
v_subject = attn @ V_patch
```

The training log reports SRCC and PLCC:

```text
final_srcc / final_plcc
quality_srcc / quality_plcc
consistency_srcc / consistency_plcc
```

By default, the best checkpoint is selected by validation `final_srcc`.
The trainer also logs `best_epoch`, `best_quality_srcc`, `best_quality_plcc`,
`no_improve`, stage name, and whether CLIP is frozen. The default training is
two-stage:

```text
Stage 1 pretrain:
  epochs = 10
  CLIP frozen
  train scorer/head only
  lr_pretrain_head = 1e-4

Stage 2 finetune:
  CLIP unfrozen
  train full model
  lr_finetune_head = 5e-6
  lr_finetune_clip = 5e-6
  max epochs = 100
  decay lr by 0.1 after finetune epoch 60
  stop if validation metric does not improve for 10 epochs
```

After pretraining, the trainer restores the best pretrain checkpoint before
unfreezing CLIP and entering finetuning, matching the CIANet training flow.

The default scoring head uses `--hidden-dim 512`, `--dropout 0.1`, and
`--weight-decay 1e-3`. Logs include `train_sem`, `train_mag`, `train_con`,
`train_fusion`, and their validation counterparts.

Evaluate a saved checkpoint:

```bash
python eval_clip_subject_agiqa.py \
  --checkpoint checkpoints/subject_agiqa/clip_subject_agiqa.pt \
  --csv datasets/cv_folds/2023_cqupt_subjects/fold_0/agiqa_2023_cqupt_test.csv \
  --image-root /path/to/AIGCIQA2023/images/allimg
```

Five-fold cross validation:

```bash
python train_clip_subject_agiqa.py \
  --cv-root datasets/cv_folds/2023_cqupt_subjects \
  --folds 0,1,2,3,4 \
  --image-root /path/to/AIGCIQA2023/images/allimg \
  --pretrain-epochs 10 \
  --finetune-epochs 100 \
  --finetune-patience 10 \
  --lr-pretrain-head 1e-4 \
  --lr-finetune-head 5e-6 \
  --lr-finetune-clip 5e-6 \
  --finetune-lr-decay-epoch 60 \
  --finetune-lr-decay-factor 0.1
```

Each training run writes to a separate timestamped folder under
`logs/subject_agiqa`, for example:

```text
logs/subject_agiqa/20260622_173000/
  fold_0.log
  fold_1.log
  fold_2.log
  fold_3.log
  fold_4.log
  cv_summary.csv
```

This keeps logs from different run times separated. The CV summary CSV records
each session's best quality SRCC and PLCC.

## Extract AIGCIQA2023 Subject Words

The AIGCIQA2023 prompts in `datasets/cv_folds/2023_cqupt` have been converted
to subject-aware splits under:

```text
datasets/cv_folds/2023_cqupt_subjects
```

Each row has:

```text
subjects           positive objects/regions used by the subject branch
negative_subjects  objects that should be absent in without/no prompts
```

Regenerate them with:

```bash
python scripts/extract_aigciqa2023_subjects.py
```

## Subject Attention

The scoring model still accepts an optional `subject_mask` at the module level,
but the current training and evaluation scripts intentionally do not pass one.
All subject features are produced by subject-conditioned soft attention.
