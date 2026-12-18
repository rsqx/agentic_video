# 数据集删除记录 2026-11-28

删除原因：全仓库（configs/data/scripts/src/docs/tests/external）绝对路径引用数 = 0。
REDS4 未删：被 docs/IDENTIFIER_TRAINING.md 保留为 held-out 外部测试序列。

| 数据集 | 大小 | 文件数 | 顶层内容 | 删除前 mtime |
|---|---|---|---|---|
| DF2K_raw | 22G | 19351 | DIV2K_LR_gen DIV2K_train_LR_bicubic_X2.zip Flickr2K  | 2026-10-14 16:03:43 |
| vimeo90k_triplet | 18G | 74 | data dataset_infos.json README.md  | 2026-10-14 16:03:47 |
| DIV2K_Flicker2K | 14G | 15408 | div2k div2k_unzip.log download.log README.md  | 2026-09-05 16:30:44 |
| reds-val-test | 7.4G | 3 | test_blur.zip test_sharp_bicubic.zip val_sharp.zip  | 2026-10-28 17:29:40 |
| _vrt_testsets | 1.7G | 4 | testset_DVD10.tar.gz testset_REDS4.tar.gz testset_UDM10.tar.gz testset_Vid4.tar.gz  | 2026-10-28 18:02:37 |
| lol | 664M | 1004 | lol_dataset lol_dataset.zip  | 2026-10-28 17:01:16 |
| udm10 | 295M | 640 | BDx4 GT  | 2026-10-29 20:09:01 |
| vid4 | 260M | 514 | Vid4 Vid4.zip  | 2026-10-28 17:01:15 |

合计 63.03 GiB。删除命令：`scripts/cleanup_unreferenced_datasets.py --apply`

## 重建方式
- DF2K_raw / DIV2K_Flicker2K / vimeo90k_triplet / udm10 / vid4 / _vrt_testsets / reds-val-test / lol：均为公开基准，按原论文数据页重新下载即可；未参与任何训练或流水线推理。
