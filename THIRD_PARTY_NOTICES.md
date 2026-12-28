# Third-party notices

## GMIC

[GMIC](https://github.com/nyukat/GMIC) is distributed under AGPL-3.0-or-later.

Copyright (C) 2020 Yiqiu Shen, Nan Wu, Jason Phang, Jungkyu Park, Kangning Liu, Sudarshini Tyagi, Laura Heacock, S. Gene Kim, Linda Moy, Kyunghyun Cho, Krzysztof J. Geras.

The visual model and utilities in `src/models/Gmic.py`, `src/models/gmic_modules.py`, `src/utilities/gmic_utils.py`, `src/utilities/data_augmentation_utils.py`, `src/utilities/augmentations_funcfromgmic.py` and `src/utilities/constants.py` include or adapt GMIC code. Original notices have been retained where present. CLEAR-Mammo modifications include four-view integration, Context Cluster feature extraction, device-aware masking and local checkpoint handling. Packaging changes dated 2026-12-28. See [LICENSE](LICENSE).

## Context Cluster

[Context Cluster](https://github.com/ma-xu/Context-Cluster), *Image as Set of Points*, Xu Ma and colleagues. The header in `src/models/Coc/context_cluster.py` identifies Xu Ma and the MIT license. The upstream README identifies Apache-2.0 for the majority of the repository. Both notices are included here. See [upstream repository license](LICENSES/Context-Cluster-Apache-2.0.txt) and [MIT terms](LICENSES/Context-Cluster-MIT.txt).

The local variant exposes features to the visual encoder. Changes on 2026-12-28 include imports from the installed timm package, restricted loading of checkpoint metadata, removal of a local checkpoint demonstration and suppression of optional segmentation and detection dependency messages.

## External assets

CLIP, pretrained CoC and GMIC checkpoints, research datasets and generated reports are separate assets. None are included. Dependencies are installed separately under their respective licenses.
