# Mask2Former checkpoint

MCED reads the instance-segmentation weights from

    Mask2Former/ckpts/model_final_dfa862.pkl

(`MASK2FORMER.WEIGHTS: "./ckpts/model_final_dfa862.pkl"` in
`demo/configs/mced_vod.yaml` and `demo/configs/mced_tj4d.yaml`, resolved
relative to `Mask2Former/`, the working directory of the MCED scripts).

The weights must match the model config used by the scripts,
`configs/cityscapes/instance-segmentation/swin/maskformer2_swin_large_IN21k_384_bs16_90k.yaml`:
Mask2Former for Cityscapes instance segmentation (8 classes) with a Swin-L
backbone (ImageNet-22k pretrained, 384 input). Download the checkpoint listed
for this config in the official Mask2Former model zoo
(facebookresearch/Mask2Former, `MODEL_ZOO.md`) and save it under the file name
above.

The file is not tracked in Git. It is required to generate the MCED virtual
points.
