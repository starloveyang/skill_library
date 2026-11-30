# 模型权重配置清单

本仓库保存源码、配置与项目资源。运行相关模型功能前，需要从有权限的模型存储位置取得以下权重，并放回表中对应路径。权重采用独立配置，不随本次源码快照上传。

以下大小与 SHA256 根据本地原文件计算，可用于核对模型文件完整性。

| 原相对路径 | 字节数 | SHA256 |
| --- | ---: | --- |
| `Atom/Object_Detect_Yolo/Yolo_Seg/packages/best.pt` | 22544547 | `ef32510b231e5b56df3e501fa211fbd65359860ee8673a65c50ff84b0ed8a0df` |
| `Atom/Object_Detect_Yolo/Yolo_Seg/packages/yolo11x-seg_for_5w_0411.pt` | 124785178 | `874be029678acabb4ee2b5b4fecc1a0e12675bedbda2fa9e888581a388bbacb1` |
| `Atom/Object_Detect_Yolo/Yolo_Seg/packages/yolo11x-seg_for_WAIC_0517.pt` | 124781210 | `6d5b843130cab0583c0d1d42d2a76893aac45f2f5733d2d9a8b4e04dc89038d4` |
| `Atom/Object_Detect_Yolo/Yolo_Seg/packages/yolo11x-seg_for_WAIC_0616.pt` | 124781665 | `1546929872289c234e921d5092ea08ba0937a11e218324dec29a77134207d50d` |
| `Atom/Object_Detect_Yolo/Yolo_Seg/packages/yolo26l-seg.pt` | 63700037 | `636024306410afa1732692322fba57d22ea2b1c2f07613fcee131a93d7dd380c` |
| `Behavioral/VLA/ACT_simu/packages/policy_best_ACT.ckpt` | 60572762 | `0b79c682d224779b62092190ad1eb545987d428f9874b9b0ed45f654fea2f4c4` |

`.gitignore` 已配置 `*.pt` 和 `*.ckpt`，避免常规模型权重被误提交。
